package com.surendramaran.yolov9tflite

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.widget.Toast
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.AspectRatio
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.lifecycle.lifecycleScope
import com.surendramaran.yolov9tflite.Constants.LABELS_PATH
import com.surendramaran.yolov9tflite.Constants.MODEL_PATH
import com.surendramaran.yolov9tflite.Constants.PERSON_LABELS_PATH
import com.surendramaran.yolov9tflite.Constants.PERSON_MODEL_PATH
import com.surendramaran.yolov9tflite.databinding.ActivityMainBinding
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity(), Detector.DetectorListener {
    private lateinit var binding: ActivityMainBinding
    private val isFrontCamera = false

    private var preview: Preview? = null
    private var imageAnalyzer: ImageAnalysis? = null
    private var camera: Camera? = null
    private var cameraProvider: ProcessCameraProvider? = null

    private var personDetector: Detector? = null
    private var dressDetector: Detector? = null
    private lateinit var cameraExecutor: ExecutorService

    private val compliantClasses = setOf("baju_kurung", "blazer", "necktie")

    @Volatile
    private var latestFrameBitmap: Bitmap? = null

    @Volatile
    private var latestBoxes: List<BoundingBox> = emptyList()

    private var lastAutoCaptureTime = 0L
    private val autoCaptureCooldownMs = 4000L

    private val recentComplianceHistory = ArrayDeque<Boolean>()
    private val smoothingWindowSize = 3

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)

        enableEdgeToEdge()
        setContentView(binding.root)
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.main)) { v, insets ->
            val systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom)
            insets
        }

        cameraExecutor = Executors.newSingleThreadExecutor()

        cameraExecutor.execute {
            // Stage 1: Human gatekeeper (COCO yolov8n.tflite, person class 0 only)
            personDetector = Detector(
                context = baseContext,
                modelPath = PERSON_MODEL_PATH,
                labelPath = PERSON_LABELS_PATH,
                detectorListener = this,
                message = { toast(it) },
                confidenceThreshold = 0.50F,
                maxBoxArea = 0.98F,
                targetClassIds = intArrayOf(0)
            )

            // Stage 2: Custom SRD dress code detector (model.tflite)
            dressDetector = Detector(
                context = baseContext,
                modelPath = MODEL_PATH,
                labelPath = LABELS_PATH,
                detectorListener = this,
                message = { toast(it) },
                confidenceThreshold = 0.18F,
                maxBoxArea = 0.98F
            )
        }

        if (allPermissionsGranted()) {
            startCamera()
        } else {
            ActivityCompat.requestPermissions(this, REQUIRED_PERMISSIONS, REQUEST_CODE_PERMISSIONS)
        }

        bindListeners()
    }

    private fun bindListeners() {
        binding.apply {
            isGpu.setOnCheckedChangeListener { buttonView, isChecked ->
                cameraExecutor.submit {
                    personDetector?.restart(isGpu = isChecked)
                    dressDetector?.restart(isGpu = isChecked)
                }
                if (isChecked) {
                    buttonView.background.setTint(ContextCompat.getColor(baseContext, R.color.orange))
                } else {
                    buttonView.background.setTint(Color.parseColor("#334155"))
                }
            }

            btnManualSnap.setOnClickListener {
                val frame = latestFrameBitmap
                val boxes = latestBoxes
                if (frame != null && boxes.isNotEmpty()) {
                    cameraExecutor.execute {
                        ViolationStorage.saveEvidence(this@MainActivity, frame, boxes, boxes[0])
                        runOnUiThread {
                            updateLogsButtonCount()
                            Toast.makeText(this@MainActivity, "Logged detection frame!", Toast.LENGTH_SHORT).show()
                        }
                    }
                } else {
                    Toast.makeText(this@MainActivity, "No active bounding box to log.", Toast.LENGTH_SHORT).show()
                }
            }

            btnMediaAudit.setOnClickListener {
                startActivity(Intent(this@MainActivity, MediaAuditActivity::class.java))
            }

            btnOpenLogs.setOnClickListener {
                startActivity(Intent(this@MainActivity, LogsActivity::class.java))
            }
        }
    }

    private fun updateLogsButtonCount() {
        val count = ViolationStorage.getCount(this)
        binding.btnOpenLogs.text = String.format(Locale.US, "Logs (%d)", count)
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(baseContext)
        cameraProviderFuture.addListener({
            cameraProvider = cameraProviderFuture.get()
            bindCameraUseCases()
        }, ContextCompat.getMainExecutor(this))
    }

    private fun bindCameraUseCases() {
        val cameraProvider = cameraProvider ?: throw IllegalStateException("Camera initialization failed.")
        val rotation = binding.viewFinder.display.rotation

        val cameraSelector = CameraSelector.Builder()
            .requireLensFacing(CameraSelector.LENS_FACING_BACK)
            .build()

        preview = Preview.Builder()
            .setTargetAspectRatio(AspectRatio.RATIO_4_3)
            .setTargetRotation(rotation)
            .build()

        imageAnalyzer = ImageAnalysis.Builder()
            .setTargetAspectRatio(AspectRatio.RATIO_4_3)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setTargetRotation(binding.viewFinder.display.rotation)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .build()

        imageAnalyzer?.setAnalyzer(cameraExecutor) { imageProxy ->
            val bitmapBuffer = Bitmap.createBitmap(
                imageProxy.width,
                imageProxy.height,
                Bitmap.Config.ARGB_8888
            )
            imageProxy.use { bitmapBuffer.copyPixelsFromBuffer(imageProxy.planes[0].buffer) }

            val matrix = Matrix().apply {
                postRotate(imageProxy.imageInfo.rotationDegrees.toFloat())
                if (isFrontCamera) {
                    postScale(-1f, 1f, imageProxy.width.toFloat(), imageProxy.height.toFloat())
                }
            }

            val rotatedBitmap = Bitmap.createBitmap(
                bitmapBuffer, 0, 0, bitmapBuffer.width, bitmapBuffer.height,
                matrix, true
            )
            bitmapBuffer.recycle()

            latestFrameBitmap = rotatedBitmap
            runTwoStageDetection(rotatedBitmap)
        }

        cameraProvider.unbindAll()

        try {
            camera = cameraProvider.bindToLifecycle(
                this,
                cameraSelector,
                preview,
                imageAnalyzer
            )
            preview?.surfaceProvider = binding.viewFinder.surfaceProvider
        } catch (exc: Exception) {
            Log.e(TAG, "Use case binding failed", exc)
        }
    }

    private fun runTwoStageDetection(frame: Bitmap) {
        val pDetector = personDetector ?: return
        val dDetector = dressDetector ?: return

        val startTime = SystemClock.uptimeMillis()

        // STAGE 1: Detect humans only
        val persons = pDetector.detectSync(frame).filter {
            it.clsName.equals("person", ignoreCase = true)
        }

        // Gatekeeper: If no human is in frame, stay idle and clear overlay
        if (persons.isEmpty()) {
            onEmptyDetect()
            return
        }

        // STAGE 2: Crop each detected human & scan their attire
        val finalBoxes = mutableListOf<BoundingBox>()
        val imgW = frame.width
        val imgH = frame.height

        for (person in persons) {
            // Add 12% padding so collars/sleeves/hems aren't clipped
            val padX = (person.w * imgW * 0.12F).toInt()
            val padY = (person.h * imgH * 0.12F).toInt()

            val left = ((person.x1 * imgW).toInt() - padX).coerceIn(0, imgW - 1)
            val top = ((person.y1 * imgH).toInt() - padY).coerceIn(0, imgH - 1)
            val right = ((person.x2 * imgW).toInt() + padX).coerceIn(left + 1, imgW)
            val bottom = ((person.y2 * imgH).toInt() + padY).coerceIn(top + 1, imgH)

            val cropW = right - left
            val cropH = bottom - top
            if (cropW < 24 || cropH < 24) continue

            val personCrop = Bitmap.createBitmap(frame, left, top, cropW, cropH)
            val rawClothes = dDetector.detectSync(personCrop)
            personCrop.recycle()

            val validItems = rawClothes.filter {
                when (it.clsName.lowercase(Locale.US)) {
                    "baju_kurung" -> it.cnf >= 0.18F
                    "blazer" -> it.cnf >= 0.35F
                    "necktie" -> it.cnf >= 0.30F
                    else -> false
                }
            }

            if (validItems.isNotEmpty()) {
                // COMPLIANT: Draw GREEN box on the specific valid wear (baju_kurung, blazer, necktie)
                for (item in validItems) {
                    val gx1 = ((left + item.x1 * cropW) / imgW.toFloat()).coerceIn(0F, 1F)
                    val gy1 = ((top + item.y1 * cropH) / imgH.toFloat()).coerceIn(0F, 1F)
                    val gx2 = ((left + item.x2 * cropW) / imgW.toFloat()).coerceIn(0F, 1F)
                    val gy2 = ((top + item.y2 * cropH) / imgH.toFloat()).coerceIn(0F, 1F)

                    finalBoxes.add(
                        BoundingBox(
                            x1 = gx1, y1 = gy1, x2 = gx2, y2 = gy2,
                            cx = (gx1 + gx2) / 2F, cy = (gy1 + gy2) / 2F,
                            w = gx2 - gx1, h = gy2 - gy1,
                            cnf = item.cnf, cls = item.cls, clsName = item.clsName
                        )
                    )
                }
            } else {
                // NON-COMPLIANT: Draw RED box over the human
                finalBoxes.add(
                    BoundingBox(
                        x1 = person.x1, y1 = person.y1, x2 = person.x2, y2 = person.y2,
                        cx = person.cx, cy = person.cy,
                        w = person.w, h = person.h,
                        cnf = person.cnf, cls = -1, clsName = "NON-SRD"
                    )
                )
            }
        }

        val totalInferenceTime = SystemClock.uptimeMillis() - startTime

        if (finalBoxes.isEmpty()) {
            onEmptyDetect()
        } else {
            onDetect(finalBoxes, totalInferenceTime)
        }
    }

    private fun allPermissionsGranted() = REQUIRED_PERMISSIONS.all {
        ContextCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
    }

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) {
        if (it[Manifest.permission.CAMERA] == true) {
            startCamera()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        personDetector?.close()
        dressDetector?.close()
    }

    override fun onResume() {
        super.onResume()
        updateLogsButtonCount()
        if (allPermissionsGranted()) {
            startCamera()
        } else {
            requestPermissionLauncher.launch(REQUIRED_PERMISSIONS)
        }
    }

    override fun onEmptyDetect() {
        latestBoxes = emptyList()
        recentComplianceHistory.clear()
        runOnUiThread {
            binding.overlay.clear()
            binding.tvStatusTitle.text = "Scanning Corridor..."
            binding.tvComplianceBadge.text = "READY"
            binding.tvComplianceBadge.background.setTint(Color.parseColor("#334155"))
            binding.tvDetectedDetail.text = "Waiting for human subject..."
        }
    }

    override fun onDetect(boundingBoxes: List<BoundingBox>, inferenceTime: Long) {
        latestBoxes = boundingBoxes

        val hasViolationNow = boundingBoxes.any { ViolationStorage.isViolationClass(it.clsName) }
        val isCompliantNow = boundingBoxes.isNotEmpty() && !hasViolationNow

        // Update rolling 3-frame history
        recentComplianceHistory.addLast(isCompliantNow)
        if (recentComplianceHistory.size > smoothingWindowSize) {
            recentComplianceHistory.removeFirst()
        }

        // If compliant in any of the last 3 frames, suppress single-frame violation flicker
        val smoothedCompliant = recentComplianceHistory.any { it }
        val violationBox = if (!smoothedCompliant) {
            boundingBoxes.firstOrNull { ViolationStorage.isViolationClass(it.clsName) }
        } else {
            null
        }

        var autoLoggedNow = false

        if (violationBox != null && binding.switchAutoLog.isChecked) {
            val now = System.currentTimeMillis()
            val frame = latestFrameBitmap
            if (frame != null && now - lastAutoCaptureTime > autoCaptureCooldownMs) {
                lastAutoCaptureTime = now
                ViolationStorage.saveEvidence(this, frame, boundingBoxes, violationBox)
                autoLoggedNow = true
            }
        }

        runOnUiThread {
            binding.inferenceTime.text = "${inferenceTime}ms"
            binding.overlay.apply {
                setResults(boundingBoxes)
                invalidate()
            }

            if (violationBox != null) {
                binding.tvStatusTitle.text = "Improper Attire Detected"
                binding.tvComplianceBadge.text = "VIOLATION"
                binding.tvComplianceBadge.background.setTint(Color.parseColor("#DC2626"))
                binding.tvDetectedDetail.text = String.format(
                    Locale.US, "Flagged: %s (%.0f%%)",
                    violationBox.clsName.uppercase(Locale.US), violationBox.cnf * 100f
                )
            } else if (boundingBoxes.isNotEmpty()) {
                val top = boundingBoxes[0]
                binding.tvStatusTitle.text = "Dress Code Compliant"
                binding.tvComplianceBadge.text = "PASS"
                binding.tvComplianceBadge.background.setTint(Color.parseColor("#059669"))
                binding.tvDetectedDetail.text = String.format(
                    Locale.US, "Verified: %s (%.0f%%)",
                    top.clsName.uppercase(Locale.US), top.cnf * 100f
                )
            }

            if (autoLoggedNow) {
                updateLogsButtonCount()
            }
        }
    }

    private fun toast(message: String) {
        lifecycleScope.launch(Dispatchers.Main) {
            Toast.makeText(baseContext, message, Toast.LENGTH_LONG).show()
        }
    }

    companion object {
        private const val TAG = "Camera"
        private const val REQUEST_CODE_PERMISSIONS = 10
        private val REQUIRED_PERMISSIONS = mutableListOf(
            Manifest.permission.CAMERA
        ).toTypedArray()
    }
}