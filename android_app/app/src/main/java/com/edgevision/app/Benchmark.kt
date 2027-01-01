package com.edgevision.app

data class BenchmarkResult(
    val images: Int,
    val correct: Int,
    val medianMs: Double,
    val p90Ms: Double,
)

object Benchmark {
    private const val PIXELS = 3 * Preprocess.SIZE * Preprocess.SIZE
    private const val RECORD = 1 + PIXELS

    /** [data] is test_images.bin: 1 label byte then 3072 RGB bytes per image. */
    fun run(classifier: Classifier, data: ByteArray, warmup: Int = 50): BenchmarkResult {
        val count = data.size / RECORD
        val input = FloatArray(PIXELS)
        fun load(i: Int) {
            for (p in 0 until PIXELS) input[p] = (data[i * RECORD + 1 + p].toInt() and 0xFF).toFloat()
        }

        load(0)
        repeat(warmup) { classifier.classify(input) }

        val times = DoubleArray(count)
        var correct = 0
        for (i in 0 until count) {
            load(i)
            val prediction = classifier.classify(input)
            times[i] = prediction.millis
            if (prediction.classIndex == data[i * RECORD].toInt()) correct++
        }
        times.sort()
        return BenchmarkResult(count, correct, times[count / 2], times[count * 9 / 10])
    }
}
