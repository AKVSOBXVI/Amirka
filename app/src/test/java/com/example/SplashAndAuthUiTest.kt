package com.example

import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onAllNodesWithTag
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [36])
class SplashAndAuthUiTest {

    @get:Rule
    val composeRule = createAndroidComposeRule<MainActivity>()

    @Test
    fun splashScreen_displaysOfficialLogoAndAutoTransitionsToGoogleSignIn() {
        composeRule.mainClock.autoAdvance = false
        composeRule.mainClock.advanceTimeByFrame()
        composeRule.onNodeWithTag("splash_screen").assertIsDisplayed()

        // Advance 600ms inside the 2s window to confirm logo fade-in is visible
        composeRule.mainClock.advanceTimeBy(600L)
        composeRule.onNodeWithTag("splash_logo_image").assertIsDisplayed()

        // Advance past the 2-second splash to enter AuthScreen cleanly
        composeRule.mainClock.autoAdvance = true
        composeRule.mainClock.advanceTimeBy(2300L)
        composeRule.waitUntil(timeoutMillis = 5000L) {
            composeRule.onAllNodesWithTag("auth_screen").fetchSemanticsNodes().isNotEmpty() &&
                composeRule.onAllNodesWithTag("splash_screen").fetchSemanticsNodes().isEmpty()
        }
        composeRule.onNodeWithTag("auth_screen").assertIsDisplayed()
        composeRule.onNodeWithTag("google_sign_in_button").performScrollTo()
        composeRule.onNodeWithTag("google_sign_in_button").assertIsDisplayed()
        composeRule.onNodeWithTag("google_sign_in_button").performClick()
    }
}
