package com.edgevision.app

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Debug
import android.provider.MediaStore
import android.view.View
import android.view.WindowManager
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.ImageView
import android.widget.Spinner
import android.widget.TextView
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import java.util.Locale
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private data class Model(val title: String, val asset: String)

    private val models = listOf(
        Model("MobileNetV3-Small INT8", "mobilenet_int8.onnx"),
        Model("MobileNetV3-Small FP32", "mobilenet_fp32.onnx"),
        Model("Custom CNN INT8", "cnn_int8.onnx"),
        Model("Custom CNN FP32", "cnn_fp32.onnx"),
    )

    // Every model call happens on this one thread.
    private val worker = Executors.newSingleThreadExecutor()
    private var classifier: Classifier? = null
    private lateinit var labels: List<String>

    private lateinit var photo: ImageView
    private lateinit var cameraPreview: PreviewView
    private lateinit var result: TextView
    private lateinit var benchmarkResult: TextView
    private lateinit var cameraButton: Button
    private lateinit var benchmarkButton: Button
    private lateinit var modelSpinner: Spinner

    private var cameraProvider: ProcessCameraProvider? = null
    private var cameraOn = false
    private var lastPhoto: Bitmap? = null

    private val pickPhoto =
        registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
            if (uri != null) showPhoto(uri)
        }

    private val askCamera =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera() else result.setText(R.string.camera_denied)
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        val root = findViewById<View>(R.id.root)
        ViewCompat.setOnApplyWindowInsetsListener(root) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }

        photo = findViewById(R.id.photo)
        cameraPreview = findViewById(R.id.cameraPreview)
        result = findViewById(R.id.result)
        benchmarkResult = findViewById(R.id.benchmarkResult)
        cameraButton = findViewById(R.id.cameraButton)
        benchmarkButton = findViewById(R.id.benchmarkButton)
        modelSpinner = findViewById(R.id.modelSpinner)
        labels = assets.open("labels.txt").bufferedReader().readLines().filter { it.isNotBlank() }

        modelSpinner.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_dropdown_item, models.map { it.title })
        modelSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                loadModel(models[position])
                lastPhoto?.let { classify(it) }
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }

        findViewById<Button>(R.id.galleryButton).setOnClickListener {
            stopCamera()
            pickPhoto.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
        }
        cameraButton.setOnClickListener {
            when {
                cameraOn -> stopCamera()
                ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
                    PackageManager.PERMISSION_GRANTED -> startCamera()
                else -> askCamera.launch(Manifest.permission.CAMERA)
            }
        }
        benchmarkButton.setOnClickListener { runBenchmark() }
    }

    override fun onDestroy() {
        super.onDestroy()
        worker.execute { classifier?.close() }
        worker.shutdown()
    }

    private fun readAsset(name: String): ByteArray = assets.open(name).use { it.readBytes() }

    private fun loadModel(model: Model) = onWorker {
        classifier?.close()
        classifier = null
        classifier = Classifier(readAsset(model.asset))
    }

    /** Runs [work] on the model thread and shows any failure on screen. */
    private fun onWorker(work: () -> Unit) = worker.execute {
        try {
            work()
        } catch (e: Exception) {
            runOnUiThread { result.text = getString(R.string.app_name) + ": ${e.message}" }
        }
    }

    // Photo ------------------------------------------------------------------

    private fun showPhoto(uri: Uri) = onWorker {
        val bitmap = decode(uri)
        runOnUiThread {
            lastPhoto = bitmap
            photo.setImageBitmap(bitmap)
            photo.visibility = View.VISIBLE
        }
        describe(bitmap)
    }

    private fun decode(uri: Uri): Bitmap {
        if (Build.VERSION.SDK_INT >= 28) {
            return ImageDecoder.decodeBitmap(ImageDecoder.createSource(contentResolver, uri)) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                val shortSide = minOf(info.size.width, info.size.height)
                decoder.setTargetSampleSize((shortSide / 512).coerceAtLeast(1))
            }
        }
        @Suppress("DEPRECATION")
        return MediaStore.Images.Media.getBitmap(contentResolver, uri)
    }

    private fun classify(bitmap: Bitmap) = onWorker { describe(bitmap) }

    private fun describe(source: Bitmap) {
        val model = classifier ?: return
        val shortSide = minOf(source.width, source.height)
        val bitmap = if (shortSide >= Preprocess.SIZE) source else Bitmap.createScaledBitmap(
            source,
            source.width * Preprocess.SIZE / shortSide + 1,
            source.height * Preprocess.SIZE / shortSide + 1,
            true,
        )
        val pixels = IntArray(bitmap.width * bitmap.height)
        bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
        val prediction = model.classify(Preprocess.toInput(pixels, bitmap.width, bitmap.height))

        val top = prediction.probabilities.indices
            .sortedByDescending { prediction.probabilities[it] }.take(3)
        val text = top.joinToString("\n") {
            String.format(Locale.US, "%s  %.1f%%", labels[it], 100 * prediction.probabilities[it])
        } + String.format(Locale.US, "\nInference: %.2f ms", prediction.millis)
        runOnUiThread { result.text = text }
    }

    // Camera -----------------------------------------------------------------

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                val provider = future.get()
                val preview = Preview.Builder().build()
                preview.surfaceProvider = cameraPreview.surfaceProvider
                val analysis = ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                analysis.setAnalyzer(worker) { image ->
                    image.use {
                        if (cameraOn) describe(upright(it.toBitmap(), it.imageInfo.rotationDegrees))
                    }
                }
                val selector = if (provider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA))
                    CameraSelector.DEFAULT_BACK_CAMERA else CameraSelector.DEFAULT_FRONT_CAMERA
                provider.unbindAll()
                cameraOn = true
                provider.bindToLifecycle(this, selector, preview, analysis)
                cameraProvider = provider
                lastPhoto = null
                photo.visibility = View.GONE
                cameraPreview.visibility = View.VISIBLE
                cameraButton.setText(R.string.stop_camera)
                window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            } catch (e: Exception) {
                cameraOn = false
                result.text = e.message
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun stopCamera() {
        if (!cameraOn) return
        cameraOn = false
        cameraProvider?.unbindAll()
        cameraPreview.visibility = View.GONE
        photo.setImageDrawable(null)
        photo.visibility = View.VISIBLE
        cameraButton.setText(R.string.camera)
        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }

    private fun upright(bitmap: Bitmap, degrees: Int): Bitmap {
        if (degrees == 0) return bitmap
        val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }

    // Benchmark --------------------------------------------------------------

    private fun runBenchmark() {
        stopCamera()
        benchmarkButton.isEnabled = false
        benchmarkResult.setText(R.string.benchmarking)
        worker.execute {
            val text = try {
                val images = readAsset("test_images.bin")
                buildString {
                    append("${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE}\n")
                    for (model in models) {
                        val bytes = readAsset(model.asset)
                        val r = Classifier(bytes).use { Benchmark.run(it, images) }
                        append(String.format(Locale.US,
                            "\n%s\n  accuracy %.1f%% (%d/%d), size %.2f MB\n  median %.2f ms, p90 %.2f ms\n",
                            model.title, 100.0 * r.correct / r.images, r.correct, r.images,
                            bytes.size / 1e6, r.medianMs, r.p90Ms))
                    }
                    append(String.format(Locale.US, "\nApp memory (PSS): %.0f MB", Debug.getPss() / 1024.0))
                }
            } catch (e: Exception) {
                "Benchmark failed: ${e.message}"
            }
            runOnUiThread {
                benchmarkResult.text = text
                benchmarkButton.isEnabled = true
            }
        }
    }
}
