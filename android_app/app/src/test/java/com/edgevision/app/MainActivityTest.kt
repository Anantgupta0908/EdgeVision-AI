package com.edgevision.app

import android.os.Looper
import android.widget.Button
import android.widget.Spinner
import android.widget.TextView
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config

/** Opens the real screen in a simulated Android and runs the benchmark. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class MainActivityTest {

    @Test
    fun opensAndRunsBenchmark() {
        val activity = Robolectric.buildActivity(MainActivity::class.java).setup().get()
        assertEquals(4, activity.findViewById<Spinner>(R.id.modelSpinner).adapter.count)

        val button = activity.findViewById<Button>(R.id.benchmarkButton)
        val output = activity.findViewById<TextView>(R.id.benchmarkResult)
        button.performClick()
        assertTrue(!button.isEnabled)

        val deadline = System.currentTimeMillis() + 120_000
        while (!button.isEnabled && System.currentTimeMillis() < deadline) {
            Thread.sleep(100)
            shadowOf(Looper.getMainLooper()).idle()
        }
        println(output.text)
        assertTrue(output.text.toString(), "App memory" in output.text)
        assertEquals(4, Regex("accuracy").findAll(output.text).count())
    }
}
