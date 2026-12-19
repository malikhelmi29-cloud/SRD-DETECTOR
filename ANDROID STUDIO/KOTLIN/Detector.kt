package com.surendramaran.yolov9tflite

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.RectF
import android.os.SystemClock
import android.util.Log
import com.surendramaran.yolov9tflite.MetaData.extractNamesFromLabelFile
import com.surendramaran.yolov9tflite.MetaData.extractNamesFromMetadata
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.support.common.FileUtil
import org.tensorflow.lite.support.common.ops.CastOp
import org.tensorflow.lite.support.common.ops.NormalizeOp
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer
import java.nio.ByteBuffer
import java.nio.ByteOrder

class Detector(
    private val context: Context,
    private val modelPath: String,
    private val labelPath: String?,
    private val detectorListener: DetectorListener,
    private val message: (String) -> Unit,
    private val confidenceThreshold: Float = 0.45F,
    private val maxBoxArea: Float = 0.95F,
    private val targetClassIds: IntArray? = null
) {

    private var interpreter: Interpreter
    private var gpuDelegate: GpuDelegate? = null
    private var labels = mutableListOf<String>()

    private var isNchw = false
    private var tensorWidth = 0
    private var tensorHeight = 0
    private var numChannel = 0
    private var numElements = 0
    private var outputShape = intArrayOf()

    private var reusablePixels: IntArray? = null
    private var reusableInputBuffer: ByteBuffer? = null
    private var reusableOutputBuffer: TensorBuffer? = null

    private val imageProcessor = ImageProcessor.Builder()
        .add(NormalizeOp(INPUT_MEAN, INPUT_STANDARD_DEVIATION))
        .add(CastOp(INPUT_IMAGE_TYPE))
        .build()

    init {
        val compatList = CompatibilityList()

        val options = Interpreter.Options().apply {
            if (compatList.isDelegateSupportedOnThisDevice) {
                val delegateOptions = compatList.bestOptionsForThisDevice
                gpuDelegate = GpuDelegate(delegateOptions)
                this.addDelegate(gpuDelegate)
            } else {
                this.setNumThreads(4)
            }
        }

        val model = FileUtil.loadMappedFile(context, modelPath)
        interpreter = Interpreter(model, options)

        labels.addAll(extractNamesFromMetadata(model))
        if (labels.isEmpty()) {
            if (labelPath == null) {
                message("Model not contains metadata, provide LABELS_PATH in Constants.kt")
                labels.addAll(MetaData.TEMP_CLASSES)
            } else {
                labels.addAll(extractNamesFromLabelFile(context, labelPath))
            }
        }

        val inputShape = interpreter.getInputTensor(0)?.shape()
        val outShape = interpreter.getOutputTensor(0)?.shape()

        if (inputShape != null) {
            if (inputShape[1] == 3) {
                isNchw = true
                tensorHeight = inputShape[2]
                tensorWidth = inputShape[3]
            } else {
                isNchw = false
                tensorHeight = inputShape[1]
                tensorWidth = inputShape[2]
            }
        }

        if (outShape != null) {
            outputShape = outShape
            numChannel = outShape[1]
            numElements = outShape[2]
        }

        Log.d("YOLO_DEBUG", "Model: $modelPath | Input: ${inputShape?.contentToString()}, NCHW: $isNchw, Type: ${interpreter.getInputTensor(0).dataType()}")
        Log.d("YOLO_DEBUG", "Model: $modelPath | Output: ${outputShape.contentToString()}, Type: ${interpreter.getOutputTensor(0).dataType()}")
        Log.d("YOLO_DEBUG", "Model: $modelPath | Labels: $labels")
    }

    fun restart(isGpu: Boolean) {
        interpreter.close()
        gpuDelegate?.close()
        gpuDelegate = null

        val options = if (isGpu) {
            val compatList = CompatibilityList()
            Interpreter.Options().apply {
                if (compatList.isDelegateSupportedOnThisDevice) {
                    val delegateOptions = compatList.bestOptionsForThisDevice
                    gpuDelegate = GpuDelegate(delegateOptions)
                    this.addDelegate(gpuDelegate)
                } else {
                    this.setNumThreads(4)
                }
            }
        } else {
            Interpreter.Options().apply {
                this.setNumThreads(4)
            }
        }

        val model = FileUtil.loadMappedFile(context, modelPath)
        interpreter = Interpreter(model, options)
    }

    fun close() {
        interpreter.close()
        gpuDelegate?.close()
        gpuDelegate = null
    }

    private fun bitmapToInputBuffer(resizedBitmap: Bitmap): ByteBuffer {
        if (!isNchw) {
            val tensorImage = TensorImage(INPUT_IMAGE_TYPE)
            tensorImage.load(resizedBitmap)
            return imageProcessor.process(tensorImage).buffer
        }

        val numPixels = tensorWidth * tensorHeight
        val intValues = reusablePixels?.takeIf { it.size == numPixels }
            ?: IntArray(numPixels).also { reusablePixels = it }
        resizedBitmap.getPixels(intValues, 0, tensorWidth, 0, 0, tensorWidth, tensorHeight)

        val byteCount = 4 * 3 * numPixels
        val buffer = reusableInputBuffer?.takeIf { it.capacity() == byteCount }
            ?: ByteBuffer.allocateDirect(byteCount).order(ByteOrder.nativeOrder()).also {
                reusableInputBuffer = it
            }
        buffer.clear()

        val greenOffset = numPixels
        val blueOffset = numPixels * 2

        for (i in 0 until numPixels) {
            val pixel = intValues[i]
            buffer.putFloat(i * 4, ((pixel shr 16) and 0xFF) / 255f)
            buffer.putFloat((greenOffset + i) * 4, ((pixel shr 8) and 0xFF) / 255f)
            buffer.putFloat((blueOffset + i) * 4, (pixel and 0xFF) / 255f)
        }
        buffer.rewind()
        return buffer
    }

    private data class LetterboxResult(
        val bitmap: Bitmap,
        val scale: Float,
        val padX: Float,
        val padY: Float
    )

    private fun letterbox(src: Bitmap, targetW: Int, targetH: Int): LetterboxResult {
        val scale = minOf(targetW.toFloat() / src.width, targetH.toFloat() / src.height)
        val newW = (src.width * scale).toInt()
        val newH = (src.height * scale).toInt()
        val padX = (targetW - newW) / 2f
        val padY = (targetH - newH) / 2f

        val output = Bitmap.createBitmap(targetW, targetH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(output)
        canvas.drawColor(Color.rgb(114, 114, 114))

        val destRect = RectF(padX, padY, padX + newW, padY + newH)
        canvas.drawBitmap(src, null, destRect, null)

        return LetterboxResult(output, scale, padX, padY)
    }

    fun detect(frame: Bitmap) {
        if (tensorWidth == 0 || tensorHeight == 0 || numChannel == 0 || numElements == 0) return

        var inferenceTime = SystemClock.uptimeMillis()

        val resizedBitmap = Bitmap.createScaledBitmap(frame, tensorWidth, tensorHeight, false)
        val imageBuffer = bitmapToInputBuffer(resizedBitmap)
        if (resizedBitmap !== frame) {
            resizedBitmap.recycle()
        }

        val output = reusableOutputBuffer
            ?: TensorBuffer.createFixedSize(outputShape, OUTPUT_IMAGE_TYPE).also {
                reusableOutputBuffer = it
            }
        output.buffer.rewind()
        interpreter.run(imageBuffer, output.buffer)

        val bestBoxes = bestBox(output.floatArray)
        inferenceTime = SystemClock.uptimeMillis() - inferenceTime

        if (bestBoxes == null) {
            detectorListener.onEmptyDetect()
            return
        }

        detectorListener.onDetect(bestBoxes, inferenceTime)
    }

    fun detectSync(frame: Bitmap): List<BoundingBox> {
        if (tensorWidth == 0 || tensorHeight == 0 || numChannel == 0 || numElements == 0) {
            return emptyList()
        }

        val lb = letterbox(frame, tensorWidth, tensorHeight)
        val imageBuffer = bitmapToInputBuffer(lb.bitmap)
        lb.bitmap.recycle()

        val output = reusableOutputBuffer
            ?: TensorBuffer.createFixedSize(outputShape, OUTPUT_IMAGE_TYPE).also {
                reusableOutputBuffer = it
            }
        output.buffer.rewind()
        interpreter.run(imageBuffer, output.buffer)

        val rawBoxes = bestBox(output.floatArray) ?: return emptyList()

        val origW = frame.width.toFloat()
        val origH = frame.height.toFloat()

        return rawBoxes.mapNotNull { box ->
            val x1 = ((box.x1 * tensorWidth - lb.padX) / lb.scale / origW).coerceIn(0F, 1F)
            val y1 = ((box.y1 * tensorHeight - lb.padY) / lb.scale / origH).coerceIn(0F, 1F)
            val x2 = ((box.x2 * tensorWidth - lb.padX) / lb.scale / origW).coerceIn(0F, 1F)
            val y2 = ((box.y2 * tensorHeight - lb.padY) / lb.scale / origH).coerceIn(0F, 1F)

            val w = x2 - x1
            val h = y2 - y1
            if (w <= 0.02F || h <= 0.02F) return@mapNotNull null

            box.copy(
                x1 = x1, y1 = y1, x2 = x2, y2 = y2,
                cx = (x1 + x2) / 2F, cy = (y1 + y2) / 2F,
                w = w, h = h
            )
        }
    }

    private fun bestBox(array: FloatArray): List<BoundingBox>? {
        val boundingBoxes = mutableListOf<BoundingBox>()
        if (outputShape.size < 3) return null

        val dim1 = outputShape[1]
        val dim2 = outputShape[2]

        // Case 1: Post-NMS format [1, 300, 6] -> (x1, y1, x2, y2, conf, cls)
        if (dim2 == 6) {
            for (i in 0 until dim1) {
                val offset = i * 6
                val conf = array[offset + 4]
                val maxIdx = array[offset + 5].toInt()
                if (targetClassIds != null && maxIdx !in targetClassIds) continue
                if (conf > confidenceThreshold && maxIdx in labels.indices) {
                    var x1 = array[offset]
                    var y1 = array[offset + 1]
                    var x2 = array[offset + 2]
                    var y2 = array[offset + 3]

                    if (x2 > 2.0F || y2 > 2.0F) {
                        x1 /= tensorWidth.toFloat()
                        y1 /= tensorHeight.toFloat()
                        x2 /= tensorWidth.toFloat()
                        y2 /= tensorHeight.toFloat()
                    }

                    x1 = x1.coerceIn(0F, 1F)
                    y1 = y1.coerceIn(0F, 1F)
                    x2 = x2.coerceIn(0F, 1F)
                    y2 = y2.coerceIn(0F, 1F)

                    val clampedW = x2 - x1
                    val clampedH = y2 - y1
                    val boxArea = clampedW * clampedH

                    if (clampedW > 0.02F && clampedH > 0.02F && boxArea < maxBoxArea) {
                        boundingBoxes.add(
                            BoundingBox(
                                x1 = x1, y1 = y1, x2 = x2, y2 = y2,
                                cx = (x1 + x2) / 2F, cy = (y1 + y2) / 2F,
                                w = clampedW, h = clampedH,
                                cnf = conf, cls = maxIdx, clsName = labels[maxIdx]
                            )
                        )
                    }
                }
            }
            return if (boundingBoxes.isEmpty()) null else boundingBoxes
        }

        // Case 2: Standard [1, 8, 8400] OR Transposed [1, 8400, 8]
        val isTransposed = dim1 > dim2
        val numAnchors = if (isTransposed) dim1 else dim2
        val stride = if (isTransposed) dim2 else dim1
        val targetIds = targetClassIds

        for (c in 0 until numAnchors) {
            var maxConf = confidenceThreshold
            var maxIdx = -1

            if (targetIds != null) {
                for (clsId in targetIds) {
                    val j = clsId + 4
                    if (j < stride) {
                        val conf = if (isTransposed) array[c * stride + j] else array[c + numAnchors * j]
                        if (conf > maxConf) {
                            maxConf = conf
                            maxIdx = clsId
                        }
                    }
                }
            } else {
                for (j in 4 until stride) {
                    val conf = if (isTransposed) array[c * stride + j] else array[c + numAnchors * j]
                    if (conf > maxConf) {
                        maxConf = conf
                        maxIdx = j - 4
                    }
                }
            }

            if (maxConf > confidenceThreshold && maxIdx in labels.indices) {
                var cx = if (isTransposed) array[c * stride] else array[c]
                var cy = if (isTransposed) array[c * stride + 1] else array[c + numAnchors]
                var w = if (isTransposed) array[c * stride + 2] else array[c + numAnchors * 2]
                var h = if (isTransposed) array[c * stride + 3] else array[c + numAnchors * 3]

                if (cx > 2.0F || cy > 2.0F || w > 2.0F || h > 2.0F) {
                    cx /= tensorWidth.toFloat()
                    cy /= tensorHeight.toFloat()
                    w /= tensorWidth.toFloat()
                    h /= tensorHeight.toFloat()
                }

                val x1 = (cx - w / 2F).coerceIn(0F, 1F)
                val y1 = (cy - h / 2F).coerceIn(0F, 1F)
                val x2 = (cx + w / 2F).coerceIn(0F, 1F)
                val y2 = (cy + h / 2F).coerceIn(0F, 1F)

                val clampedW = x2 - x1
                val clampedH = y2 - y1
                val boxArea = clampedW * clampedH

                if (clampedW > 0.02F && clampedH > 0.02F && boxArea < maxBoxArea) {
                    boundingBoxes.add(
                        BoundingBox(
                            x1 = x1, y1 = y1, x2 = x2, y2 = y2,
                            cx = (x1 + x2) / 2F, cy = (y1 + y2) / 2F,
                            w = clampedW, h = clampedH,
                            cnf = maxConf, cls = maxIdx, clsName = labels[maxIdx]
                        )
                    )
                }
            }
        }

        if (boundingBoxes.isEmpty()) return null

        return applyNMS(boundingBoxes)
    }

    private fun applyNMS(boxes: List<BoundingBox>): MutableList<BoundingBox> {
        val sortedBoxes = boxes.sortedByDescending { it.cnf }.toMutableList()
        val selectedBoxes = mutableListOf<BoundingBox>()

        while (sortedBoxes.isNotEmpty()) {
            val first = sortedBoxes.first()
            selectedBoxes.add(first)
            sortedBoxes.remove(first)

            val iterator = sortedBoxes.iterator()
            while (iterator.hasNext()) {
                val nextBox = iterator.next()
                val iou = calculateIoU(first, nextBox)
                if (iou >= IOU_THRESHOLD) {
                    iterator.remove()
                }
            }
        }

        return selectedBoxes
    }

    private fun calculateIoU(box1: BoundingBox, box2: BoundingBox): Float {
        val x1 = maxOf(box1.x1, box2.x1)
        val y1 = maxOf(box1.y1, box2.y1)
        val x2 = minOf(box1.x2, box2.x2)
        val y2 = minOf(box1.y2, box2.y2)
        val intersectionArea = maxOf(0F, x2 - x1) * maxOf(0F, y2 - y1)
        val box1Area = box1.w * box1.h
        val box2Area = box2.w * box2.h
        val unionArea = box1Area + box2Area - intersectionArea
        return if (unionArea <= 0F) 0F else intersectionArea / unionArea
    }

    interface DetectorListener {
        fun onEmptyDetect()
        fun onDetect(boundingBoxes: List<BoundingBox>, inferenceTime: Long)
    }

    companion object {
        private const val INPUT_MEAN = 0f
        private const val INPUT_STANDARD_DEVIATION = 255f
        private val INPUT_IMAGE_TYPE = DataType.FLOAT32
        private val OUTPUT_IMAGE_TYPE = DataType.FLOAT32
        private const val IOU_THRESHOLD = 0.5F
    }
}