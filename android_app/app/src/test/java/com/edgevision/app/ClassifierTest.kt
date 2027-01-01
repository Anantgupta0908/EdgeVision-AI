package com.edgevision.app

import java.io.File
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

/** Runs the app's real inference code on the computer, against Python's results. */
class ClassifierTest {
    private val assets = File("src/main/assets")

    @Test
    fun matchesPythonOnTestImages() {
        val expected = File("../../results/android_expected.json").readText()
        val data = File(assets, "test_images.bin").readBytes()
        for (name in listOf("mobilenet_int8", "mobilenet_fp32", "cnn_int8", "cnn_fp32")) {
            val want = Regex("\"$name\": (\\d+)").find(expected)!!.groupValues[1].toInt()
            Classifier(File(assets, "$name.onnx").readBytes()).use {
                val got = Benchmark.run(it, data, warmup = 1)
                println("$name: ${got.correct}/${got.images}, Python $want")
                assertEquals(500, got.images)
                // INT8 rounding can differ slightly between CPUs.
                assertEquals(want.toDouble(), got.correct.toDouble(), if ("int8" in name) 5.0 else 0.0)
            }
        }
    }

    @Test
    fun keepsChannelOrderAndPosition() {
        val pixels = IntArray(32 * 32) { (0xFF shl 24) or (10 shl 16) or (20 shl 8) or 30 }
        pixels[1] = (0xFF shl 24) or (200 shl 16) or (100 shl 8) or 50
        val out = Preprocess.toInput(pixels, 32, 32)
        assertArrayEquals(floatArrayOf(10f, 200f, 10f), out.copyOfRange(0, 3), 0f)
        assertEquals(100f, out[1024 + 1], 0f)
        assertEquals(50f, out[2048 + 1], 0f)
    }

    @Test
    fun cropsCentreAndAverages() {
        // 128 x 64: grey bars left and right, checkerboard 0/100 in the centre square.
        val pixels = IntArray(128 * 64) { i ->
            val x = i % 128
            val v = if (x < 32 || x >= 96) 255 else if ((x + i / 128) % 2 == 0) 0 else 100
            (0xFF shl 24) or (v shl 16) or (v shl 8) or v
        }
        assertArrayEquals(FloatArray(3072) { 50f }, Preprocess.toInput(pixels, 128, 64), 0f)
    }
}
