package com.surendramaran.yolov9tflite

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

object ViolationStorage {
    private const val FOLDER_NAME = "srd_violations"

    data class ViolationItem(
        val imageFile: File,
        val label: String,
        val confidence: String,
        val formattedDate: String
    )

    fun isViolationClass(className: String): Boolean {
        val clean = className.trim()
        return clean.equals("casual_top", ignoreCase = true) ||
                clean.equals("non_compliant", ignoreCase = true) ||
                clean.equals("non-srd", ignoreCase = true)
    }

    fun renderAnnotatedBitmap(source: Bitmap, boxes: List<BoundingBox>): Bitmap {
        val mutable = source.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(mutable)
        val w = mutable.width.toFloat()
        val h = mutable.height.toFloat()

        val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = maxOf(10f, w * 0.015f)
        }
        val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
        }
        val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            textSize = maxOf(30f, w * 0.042f)
            isFakeBoldText = true
        }

        for (box in boxes) {
            val violation = isViolationClass(box.clsName)
            val color = if (violation) Color.parseColor("#EF4444") else Color.parseColor("#10B981")
            boxPaint.color = color
            bgPaint.color = color

            val left = maxOf(6f, box.x1 * w)
            val top = maxOf(6f, box.y1 * h)
            val right = minOf(w - 6f, box.x2 * w)
            val bottom = minOf(h - 6f, box.y2 * h)

            val rect = RectF(left, top, right, bottom)
            canvas.drawRoundRect(rect, 14f, 14f, boxPaint)

            val prefix = if (violation) "VIOLATION: " else "PASS: "
            val caption = String.format(
                Locale.US, "%s%s %.0f%%",
                prefix, box.clsName.uppercase(Locale.US), box.cnf * 100f
            )
            val textW = textPaint.measureText(caption)
            val textH = textPaint.textSize + 18f

            val pillTop = if (top - textH >= 4f) top - textH else top + 4f

            canvas.drawRoundRect(
                RectF(left, pillTop, minOf(w - 6f, left + textW + 24f), pillTop + textH),
                8f, 8f, bgPaint
            )
            canvas.drawText(caption, left + 12f, pillTop + textH - 12f, textPaint)
        }
        return mutable
    }

    fun saveEvidence(context: Context, frameBitmap: Bitmap, allBoxes: List<BoundingBox>, primaryBox: BoundingBox) {
        try {
            val dir = File(context.filesDir, FOLDER_NAME).apply { if (!exists()) mkdirs() }
            val annotated = renderAnnotatedBitmap(frameBitmap, allBoxes)
            val now = System.currentTimeMillis()
            val confPct = Math.round(primaryBox.cnf * 100f)
            val fileName = String.format(
                Locale.US, "VIOLATION__%s__%d__%d.jpg",
                primaryBox.clsName, confPct, now
            )

            FileOutputStream(File(dir, fileName)).use { fos ->
                annotated.compress(Bitmap.CompressFormat.JPEG, 90, fos)
            }
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }

    fun getAllViolations(context: Context): List<ViolationItem> {
        val dir = File(context.filesDir, FOLDER_NAME)
        if (!dir.exists()) return emptyList()

        val files = dir.listFiles { _, name -> name.endsWith(".jpg") } ?: return emptyList()
        return files.sortedByDescending { it.lastModified() }.map { file ->
            val parts = file.name.removeSuffix(".jpg").split("__")
            val label = if (parts.size > 1) parts[1].uppercase(Locale.US) else "IMPROPER ATTIRE"
            val conf = if (parts.size > 2) "${parts[2]}%" else ""
            val ts = parts.getOrNull(3)?.toLongOrNull() ?: file.lastModified()
            val dateStr = SimpleDateFormat("dd MMM yyyy, hh:mm:ss a", Locale.US).format(Date(ts))
            ViolationItem(file, label, conf, dateStr)
        }
    }

    fun getCount(context: Context): Int = getAllViolations(context).size

    fun clearAll(context: Context) {
        val dir = File(context.filesDir, FOLDER_NAME)
        dir.listFiles()?.forEach { it.delete() }
    }
}