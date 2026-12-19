package com.surendramaran.yolov9tflite

import android.content.Context
import android.graphics.Bitmap
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.media.MediaMuxer
import android.net.Uri
import android.view.Surface
import java.io.File
import java.util.Locale

object VideoAnnotator {

    private val compliantClasses = setOf("baju_kurung", "blazer", "necktie")

    data class VideoAuditResult(
        val outputFile: File,
        val totalFramesProcessed: Int,
        val violationFramesCount: Int
    )

    private fun runTwoStageOnFrame(
        frame: Bitmap,
        personDetector: Detector,
        dressDetector: Detector
    ): List<BoundingBox> {
        val persons = personDetector.detectSync(frame).filter {
            it.clsName.equals("person", ignoreCase = true)
        }
        if (persons.isEmpty()) return emptyList()

        val finalBoxes = mutableListOf<BoundingBox>()
        val imgW = frame.width
        val imgH = frame.height

        for (person in persons) {
            val left = (person.x1 * imgW).toInt().coerceIn(0, imgW - 1)
            val top = (person.y1 * imgH).toInt().coerceIn(0, imgH - 1)
            val right = (person.x2 * imgW).toInt().coerceIn(left + 1, imgW)
            val bottom = (person.y2 * imgH).toInt().coerceIn(top + 1, imgH)

            val cropW = right - left
            val cropH = bottom - top
            if (cropW < 24 || cropH < 24) continue

            val personCrop = Bitmap.createBitmap(frame, left, top, cropW, cropH)
            val rawClothes = dressDetector.detectSync(personCrop)
            personCrop.recycle()

            val validItems = rawClothes.filter {
                it.clsName.lowercase(Locale.US) in compliantClasses
            }

            if (validItems.isNotEmpty()) {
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
        return finalBoxes
    }

    fun processVideo(
        context: Context,
        videoUri: Uri,
        personDetector: Detector,
        dressDetector: Detector,
        onProgress: (Int) -> Unit
    ): VideoAuditResult {
        val retriever = MediaMetadataRetriever()
        retriever.setDataSource(context, videoUri)

        val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
            ?.toLongOrNull() ?: 0L
        val rawW = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)
            ?.toIntOrNull() ?: 480
        val rawH = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)
            ?.toIntOrNull() ?: 640
        val rotation = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)
            ?.toIntOrNull() ?: 0

        val isRotated = rotation == 90 || rotation == 270
        val srcW = if (isRotated) rawH else rawW
        val srcH = if (isRotated) rawW else rawH

        // Scale down to max 480px width (even dimensions required by H.264 encoder)
        val scale = minOf(1f, 480f / srcW.toFloat())
        val outW = ((srcW * scale).toInt() / 2) * 2
        val outH = ((srcH * scale).toInt() / 2) * 2

        val fps = 6
        val stepUs = 1_000_000L / fps
        val totalDurationUs = durationMs * 1000L

        val outFile = File(context.cacheDir, "annotated_audit_${System.currentTimeMillis()}.mp4")
        if (outFile.exists()) outFile.delete()

        val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, outW, outH).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
            setInteger(MediaFormat.KEY_BIT_RATE, 1_500_000)
            setInteger(MediaFormat.KEY_FRAME_RATE, fps)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
        }

        val encoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
        encoder.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        val inputSurface: Surface = encoder.createInputSurface()
        encoder.start()

        val muxer = MediaMuxer(outFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        var trackIndex = -1
        var muxerStarted = false
        val bufferInfo = MediaCodec.BufferInfo()

        fun drainEncoder(endOfStream: Boolean) {
            if (endOfStream) encoder.signalEndOfInputStream()
            while (true) {
                val status = encoder.dequeueOutputBuffer(bufferInfo, 10_000L)
                if (status == MediaCodec.INFO_TRY_AGAIN_LATER) {
                    if (!endOfStream) break
                } else if (status == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    trackIndex = muxer.addTrack(encoder.outputFormat)
                    muxer.start()
                    muxerStarted = true
                } else if (status >= 0) {
                    val encodedData = encoder.getOutputBuffer(status) ?: continue
                    if (bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) {
                        bufferInfo.size = 0
                    }
                    if (bufferInfo.size != 0 && muxerStarted) {
                        encodedData.position(bufferInfo.offset)
                        encodedData.limit(bufferInfo.offset + bufferInfo.size)
                        muxer.writeSampleData(trackIndex, encodedData, bufferInfo)
                    }
                    encoder.releaseOutputBuffer(status, false)
                    if (bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) break
                }
            }
        }

        var timeUs = 0L
        var frameCount = 0
        var violationFrames = 0
        var lastLoggedTimeUs = -4_000_000L

        try {
            while (timeUs <= totalDurationUs) {
                val rawFrame = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                if (rawFrame != null) {
                    val scaled = Bitmap.createScaledBitmap(rawFrame, outW, outH, true)
                    val boxes = runTwoStageOnFrame(scaled, personDetector, dressDetector)
                    val annotated = ViolationStorage.renderAnnotatedBitmap(scaled, boxes)

                    val violationBox = boxes.firstOrNull {
                        ViolationStorage.isViolationClass(it.clsName)
                    }
                    if (violationBox != null) {
                        violationFrames++
                        if (timeUs - lastLoggedTimeUs >= 3_000_000L) {
                            lastLoggedTimeUs = timeUs
                            ViolationStorage.saveEvidence(context, scaled, boxes, violationBox)
                        }
                    }

                    val canvas = inputSurface.lockCanvas(null)
                    canvas.drawBitmap(annotated, 0f, 0f, null)
                    inputSurface.unlockCanvasAndPost(canvas)

                    drainEncoder(false)
                    frameCount++
                    if (totalDurationUs > 0) {
                        onProgress(((timeUs * 100) / totalDurationUs).toInt().coerceIn(0, 100))
                    }
                }
                timeUs += stepUs
            }
            drainEncoder(true)
        } finally {
            retriever.release()
            encoder.stop()
            encoder.release()
            if (muxerStarted) {
                muxer.stop()
            }
            muxer.release()
        }

        return VideoAuditResult(outFile, frameCount, violationFrames)
    }
}