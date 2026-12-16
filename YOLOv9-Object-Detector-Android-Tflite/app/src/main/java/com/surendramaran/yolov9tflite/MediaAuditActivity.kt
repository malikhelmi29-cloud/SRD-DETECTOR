package com.surendramaran.yolov9tflite

import android.content.ContentValues
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.view.View
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.MediaController
import android.widget.TextView
import android.widget.Toast
import android.widget.VideoView
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.lifecycle.lifecycleScope
import com.google.android.material.appbar.MaterialToolbar
import com.google.android.material.button.MaterialButton
import com.surendramaran.yolov9tflite.Constants.LABELS_PATH
import com.surendramaran.yolov9tflite.Constants.MODEL_PATH
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale

class MediaAuditActivity : AppCompatActivity() {

    private var detector: Detector? = null
    private var cameraPhotoUri: Uri? = null

    private var annotatedBitmapResult: Bitmap? = null
    private var annotatedVideoFileResult: File? = null

    private lateinit var ivResultPhoto: ImageView
    private lateinit var vvResultVideo: VideoView
    private lateinit var tvPlaceholder: TextView
    private lateinit var loadingOverlay: LinearLayout
    private lateinit var tvProgressText: TextView
    private lateinit var tvAuditSummary: TextView
    private lateinit var btnSaveToGallery: MaterialButton

    private val pickPhotoLauncher = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        uri?.let { processImageUri(it) }
    }

    private val pickVideoLauncher = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        uri?.let { processVideoUri(it) }
    }

    private val takePictureLauncher = registerForActivityResult(ActivityResultContracts.TakePicture()) { success ->
        if (success) {
            cameraPhotoUri?.let { processImageUri(it) }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContentView(R.layout.activity_media_audit)

        val toolbar = findViewById<MaterialToolbar>(R.id.toolbarAudit)
        ViewCompat.setOnApplyWindowInsetsListener(toolbar) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(0, bars.top, 0, 0)
            insets
        }
        toolbar.setNavigationOnClickListener { finish() }

        ivResultPhoto = findViewById(R.id.ivResultPhoto)
        vvResultVideo = findViewById(R.id.vvResultVideo)
        tvPlaceholder = findViewById(R.id.tvPlaceholder)
        loadingOverlay = findViewById(R.id.loadingOverlay)
        tvProgressText = findViewById(R.id.tvProgressText)
        tvAuditSummary = findViewById(R.id.tvAuditSummary)
        btnSaveToGallery = findViewById(R.id.btnSaveToGallery)

        lifecycleScope.launch(Dispatchers.IO) {
            detector = Detector(baseContext, MODEL_PATH, LABELS_PATH, object : Detector.DetectorListener {
                override fun onEmptyDetect() {}
                override fun onDetect(boundingBoxes: List<BoundingBox>, inferenceTime: Long) {}
            }) {}
        }

        findViewById<MaterialButton>(R.id.btnPickPhoto).setOnClickListener {
            pickPhotoLauncher.launch("image/*")
        }

        findViewById<MaterialButton>(R.id.btnPickVideo).setOnClickListener {
            pickVideoLauncher.launch("video/*")
        }

        findViewById<MaterialButton>(R.id.btnTakePhoto).setOnClickListener {
            val photoFile = File(cacheDir, "audit_cam_${System.currentTimeMillis()}.jpg")
            val uri = FileProvider.getUriForFile(this, "${packageName}.fileprovider", photoFile)
            cameraPhotoUri = uri
            takePictureLauncher.launch(uri)
        }

        btnSaveToGallery.setOnClickListener {
            saveCurrentResultToGallery()
        }
    }

    private fun processImageUri(uri: Uri) {
        loadingOverlay.visibility = View.VISIBLE
        tvProgressText.text = "Scanning image..."
        vvResultVideo.stopPlayback()
        vvResultVideo.visibility = View.GONE

        lifecycleScope.launch(Dispatchers.IO) {
            val source = ImageDecoder.createSource(contentResolver, uri)
            val bitmap = ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
                decoder.isMutableRequired = true
            }

            val det = detector ?: return@launch
            val boxes = det.detectSync(bitmap)
            val annotated = ViolationStorage.renderAnnotatedBitmap(bitmap, boxes)

            val violation = boxes.firstOrNull { ViolationStorage.isViolationClass(it.clsName) && it.cnf >= 0.65f }
            if (violation != null) {
                ViolationStorage.saveEvidence(this@MediaAuditActivity, bitmap, boxes, violation)
            }

            withContext(Dispatchers.Main) {
                loadingOverlay.visibility = View.GONE
                tvPlaceholder.visibility = View.GONE
                ivResultPhoto.visibility = View.VISIBLE
                ivResultPhoto.setImageBitmap(annotated)

                annotatedBitmapResult = annotated
                annotatedVideoFileResult = null
                btnSaveToGallery.isEnabled = true

                tvAuditSummary.text = when {
                    violation != null -> String.format(
                        Locale.US, "VIOLATION DETECTED: %s (%.0f%%) — Logged to Audit",
                        violation.clsName.uppercase(Locale.US), violation.cnf * 100f
                    )
                    boxes.isNotEmpty() -> String.format(
                        Locale.US, "COMPLIANT: %s (%.0f%%)",
                        boxes[0].clsName.uppercase(Locale.US), boxes[0].cnf * 100f
                    )
                    else -> "No dress code items detected above 65% threshold."
                }
            }
        }
    }

    private fun processVideoUri(uri: Uri) {
        loadingOverlay.visibility = View.VISIBLE
        tvProgressText.text = "Processing video... 0%"
        ivResultPhoto.visibility = View.GONE

        lifecycleScope.launch(Dispatchers.IO) {
            val det = detector ?: return@launch
            val result = VideoAnnotator.processVideo(this@MediaAuditActivity, uri, det) { pct ->
                runOnUiThread { tvProgressText.text = "Processing video... $pct%" }
            }

            withContext(Dispatchers.Main) {
                loadingOverlay.visibility = View.GONE
                tvPlaceholder.visibility = View.GONE
                vvResultVideo.visibility = View.VISIBLE

                annotatedBitmapResult = null
                annotatedVideoFileResult = result.outputFile
                btnSaveToGallery.isEnabled = true

                val controller = MediaController(this@MediaAuditActivity)
                controller.setAnchorView(vvResultVideo)
                vvResultVideo.setMediaController(controller)
                vvResultVideo.setVideoURI(Uri.fromFile(result.outputFile))
                vvResultVideo.start()

                tvAuditSummary.text = String.format(
                    Locale.US, "Video Audited: %d frames scanned | %d violation frames flagged",
                    result.totalFramesProcessed, result.violationFramesCount
                )
            }
        }
    }

    private fun saveCurrentResultToGallery() {
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                annotatedBitmapResult?.let { bmp ->
                    val values = ContentValues().apply {
                        put(MediaStore.Images.Media.DISPLAY_NAME, "SRD_Audit_${System.currentTimeMillis()}.jpg")
                        put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                            put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/UiTM_SRD_Audit")
                        }
                    }
                    val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                    uri?.let {
                        contentResolver.openOutputStream(it)?.use { out ->
                            bmp.compress(Bitmap.CompressFormat.JPEG, 95, out)
                        }
                    }
                }

                annotatedVideoFileResult?.let { vidFile ->
                    val values = ContentValues().apply {
                        put(MediaStore.Video.Media.DISPLAY_NAME, "SRD_Video_Audit_${System.currentTimeMillis()}.mp4")
                        put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                            put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/UiTM_SRD_Audit")
                        }
                    }
                    val uri = contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
                    uri?.let {
                        contentResolver.openOutputStream(it)?.use { out ->
                            vidFile.inputStream().use { input -> input.copyTo(out) }
                        }
                    }
                }

                withContext(Dispatchers.Main) {
                    Toast.makeText(this@MediaAuditActivity, "Saved marked evidence to Gallery!", Toast.LENGTH_SHORT).show()
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    Toast.makeText(this@MediaAuditActivity, "Save failed: ${e.message}", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        detector?.close()
    }
}