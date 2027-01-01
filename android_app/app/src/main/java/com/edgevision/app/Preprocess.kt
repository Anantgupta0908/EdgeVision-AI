package com.edgevision.app

/** Pure Kotlin, so the exact same code runs in unit tests and on the phone. */
object Preprocess {
    const val SIZE = 32

    /**
     * Takes the centre square of an ARGB image, averages it down to 32 x 32 and
     * returns RGB values 0..255 as all red, all green, all blue (NCHW).
     *
     * Averaging every source pixel avoids the jagged result of plain bilinear
     * scaling when a large photo is reduced to 32 pixels. Normalization is
     * already inside the ONNX model.
     */
    fun toInput(pixels: IntArray, width: Int, height: Int): FloatArray {
        val side = minOf(width, height)
        require(side >= SIZE) { "Image must be at least $SIZE x $SIZE" }
        val left = (width - side) / 2
        val top = (height - side) / 2
        val plane = SIZE * SIZE
        val out = FloatArray(3 * plane)

        for (row in 0 until SIZE) {
            val y0 = top + row * side / SIZE
            val y1 = top + (row + 1) * side / SIZE
            for (col in 0 until SIZE) {
                val x0 = left + col * side / SIZE
                val x1 = left + (col + 1) * side / SIZE
                var red = 0L
                var green = 0L
                var blue = 0L
                for (y in y0 until y1) {
                    for (x in x0 until x1) {
                        val p = pixels[y * width + x]
                        red += (p shr 16) and 0xFF
                        green += (p shr 8) and 0xFF
                        blue += p and 0xFF
                    }
                }
                val count = ((y1 - y0) * (x1 - x0)).toFloat()
                val i = row * SIZE + col
                out[i] = red / count
                out[plane + i] = green / count
                out[2 * plane + i] = blue / count
            }
        }
        return out
    }
}
