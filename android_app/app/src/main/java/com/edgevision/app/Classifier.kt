package com.edgevision.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.exp

data class Prediction(val classIndex: Int, val probabilities: FloatArray, val millis: Double)

/** Runs one ONNX model on the CPU. Not thread safe: use it from one thread. */
class Classifier(modelBytes: ByteArray, threads: Int = 2) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession = OrtSession.SessionOptions().use { options ->
        options.setIntraOpNumThreads(threads)
        env.createSession(modelBytes, options)
    }

    fun classify(input: FloatArray): Prediction {
        val shape = longArrayOf(1, 3, Preprocess.SIZE.toLong(), Preprocess.SIZE.toLong())
        val start = System.nanoTime()
        val logits = OnnxTensor.createTensor(env, FloatBuffer.wrap(input), shape).use { tensor ->
            session.run(mapOf("image" to tensor)).use { result ->
                @Suppress("UNCHECKED_CAST")
                (result[0].value as Array<FloatArray>)[0]
            }
        }
        val millis = (System.nanoTime() - start) / 1e6
        val probabilities = softmax(logits)
        return Prediction(probabilities.indices.maxBy { probabilities[it] }, probabilities, millis)
    }

    override fun close() = session.close()

    companion object {
        fun softmax(logits: FloatArray): FloatArray {
            val max = logits.max()
            val e = FloatArray(logits.size) { exp(logits[it] - max) }
            val sum = e.sum()
            return FloatArray(e.size) { e[it] / sum }
        }
    }
}
