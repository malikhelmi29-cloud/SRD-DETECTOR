package com.surendramaran.yolov9tflite

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import androidx.core.content.ContextCompat
import java.util.Locale

class OverlayView(context: Context?, attrs: AttributeSet?) : View(context, attrs) {

    private var results = listOf<BoundingBox>()
    private var boxPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private var textBackgroundPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private var textPaint = Paint(Paint.ANTI_ALIAS_FLAG)

    private var bounds = Rect()

    init {
        initPaints()
    }

    fun clear() {
        results = listOf()
        textPaint.reset()
        textBackgroundPaint.reset()
        boxPaint.reset()
        invalidate()
        initPaints()
    }

    private fun initPaints() {
        textBackgroundPaint.color = Color.BLACK
        textBackgroundPaint.style = Paint.Style.FILL
        textBackgroundPaint.textSize = 36f

        textPaint.color = Color.WHITE
        textPaint.style = Paint.Style.FILL
        textPaint.textSize = 36f
        textPaint.isFakeBoldText = true

        boxPaint.color = ContextCompat.getColor(context!!, R.color.bounding_box_color)
        boxPaint.strokeWidth = 7f
        boxPaint.style = Paint.Style.STROKE
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        results.forEach {
            val left = it.x1 * width
            val top = it.y1 * height
            val right = it.x2 * width
            val bottom = it.y2 * height

            // Crimson Red for violation / non_compliant, Emerald Green for compliant attire
            val isViolation = ViolationStorage.isViolationClass(it.clsName)
            val statusColor = if (isViolation) {
                Color.parseColor("#EF4444")
            } else {
                Color.parseColor("#10B981")
            }
            boxPaint.color = statusColor
            textBackgroundPaint.color = statusColor

            canvas.drawRoundRect(RectF(left, top, right, bottom), 14f, 14f, boxPaint)

            val confidencePercent = (it.cnf * 100).toInt()
            val prefix = if (isViolation) "VIOLATION: " else "PASS: "
            val drawableText = "$prefix${it.clsName.uppercase(Locale.US)} $confidencePercent%"

            textPaint.getTextBounds(drawableText, 0, drawableText.length, bounds)
            val textWidth = bounds.width()
            val textHeight = bounds.height()
            val pillHeight = textHeight + BOUNDING_RECT_TEXT_PADDING * 2
            val pillTop = maxOf(0f, top - pillHeight)

            canvas.drawRoundRect(
                RectF(left, pillTop, left + textWidth + BOUNDING_RECT_TEXT_PADDING * 2, pillTop + pillHeight),
                8f,
                8f,
                textBackgroundPaint
            )
            canvas.drawText(
                drawableText,
                left + BOUNDING_RECT_TEXT_PADDING,
                pillTop + pillHeight - BOUNDING_RECT_TEXT_PADDING,
                textPaint
            )
        }
    }

    fun setResults(boundingBoxes: List<BoundingBox>) {
        results = boundingBoxes
        invalidate()
    }

    companion object {
        private const val BOUNDING_RECT_TEXT_PADDING = 10
    }
}