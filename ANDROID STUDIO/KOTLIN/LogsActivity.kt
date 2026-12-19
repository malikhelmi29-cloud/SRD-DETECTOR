package com.surendramaran.yolov9tflite

import android.app.Dialog
import android.graphics.BitmapFactory
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ImageView
import android.widget.TextView
import androidx.activity.enableEdgeToEdge
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.recyclerview.widget.GridLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.appbar.MaterialToolbar
import com.google.android.material.button.MaterialButton
import java.util.Locale

class LogsActivity : AppCompatActivity() {
    private lateinit var recyclerViolations: RecyclerView
    private lateinit var tvTotalViolations: TextView
    private lateinit var tvEmptyState: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContentView(R.layout.activity_logs)

        val toolbar = findViewById<MaterialToolbar>(R.id.toolbarLogs)
        ViewCompat.setOnApplyWindowInsetsListener(toolbar) { v, insets ->
            val systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(0, systemBars.top, 0, 0)
            insets
        }
        toolbar.setNavigationOnClickListener { finish() }

        tvTotalViolations = findViewById(R.id.tvTotalViolations)
        tvEmptyState = findViewById(R.id.tvEmptyState)
        recyclerViolations = findViewById(R.id.recyclerViolations)
        recyclerViolations.layoutManager = GridLayoutManager(this, 2)

        findViewById<MaterialButton>(R.id.btnClearAll).setOnClickListener {
            AlertDialog.Builder(this)
                .setTitle("Clear Violation Logs?")
                .setMessage("This will permanently delete all saved evidence photos.")
                .setPositiveButton("Delete All") { _, _ ->
                    ViolationStorage.clearAll(this)
                    loadLogs()
                }
                .setNegativeButton("Cancel", null)
                .show()
        }

        loadLogs()
    }

    private fun loadLogs() {
        val items = ViolationStorage.getAllViolations(this)
        tvTotalViolations.text = String.format(Locale.US, "%d Cases Logged", items.size)

        if (items.isEmpty()) {
            tvEmptyState.visibility = View.VISIBLE
            recyclerViolations.visibility = View.GONE
        } else {
            tvEmptyState.visibility = View.GONE
            recyclerViolations.visibility = View.VISIBLE
            recyclerViolations.adapter = LogAdapter(items) { showFullImageDialog(it) }
        }
    }

    private fun showFullImageDialog(item: ViolationStorage.ViolationItem) {
        val dialog = Dialog(this, android.R.style.Theme_Black_NoTitleBar_Fullscreen)
        val fullView = ImageView(this).apply {
            setImageBitmap(BitmapFactory.decodeFile(item.imageFile.absolutePath))
            scaleType = ImageView.ScaleType.FIT_CENTER
            setOnClickListener { dialog.dismiss() }
        }
        dialog.setContentView(fullView)
        dialog.show()
    }

    private class LogAdapter(
        private val items: List<ViolationStorage.ViolationItem>,
        private val onClick: (ViolationStorage.ViolationItem) -> Unit
    ) : RecyclerView.Adapter<LogAdapter.ViewHolder>() {

        class ViewHolder(view: View) : RecyclerView.ViewHolder(view) {
            val ivEvidence: ImageView = view.findViewById(R.id.ivEvidence)
            val tvClassBadge: TextView = view.findViewById(R.id.tvClassBadge)
            val tvTimestamp: TextView = view.findViewById(R.id.tvTimestamp)
        }

        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): ViewHolder {
            val v = LayoutInflater.from(parent.context)
                .inflate(R.layout.item_violation_log, parent, false)
            return ViewHolder(v)
        }

        override fun onBindViewHolder(holder: ViewHolder, position: Int) {
            val item = items[position]
            holder.tvClassBadge.text = "VIOLATION: ${item.label} (${item.confidence})"
            holder.tvTimestamp.text = item.formattedDate
            holder.ivEvidence.setImageBitmap(BitmapFactory.decodeFile(item.imageFile.absolutePath))
            holder.itemView.setOnClickListener { onClick(item) }
        }

        override fun getItemCount(): Int = items.size
    }
}