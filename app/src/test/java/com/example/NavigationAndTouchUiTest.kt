package com.example

import android.app.Application
import android.content.Context
import androidx.compose.material3.windowsizeclass.ExperimentalMaterial3WindowSizeClassApi
import androidx.compose.material3.windowsizeclass.WindowSizeClass
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.getValue
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsSelected
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.hasTestTag
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithTag
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performScrollToNode
import androidx.compose.ui.test.performTouchInput
import androidx.compose.ui.test.swipeLeft
import androidx.compose.ui.test.swipeRight
import androidx.compose.ui.unit.DpSize
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import androidx.test.core.app.ApplicationProvider
import com.example.ads.AdMobManager
import com.example.data.AccountRepository
import com.example.domain.model.UserAccountProfile
import com.example.ui.GhaddAlBasarApp
import com.example.ui.GhaddViewModel
import com.example.ui.theme.GhaddAlBasarTheme
import com.google.firebase.auth.FirebaseUser
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

private class InMemoryAccountRepository(
    initialProfile: UserAccountProfile = UserAccountProfile(
        id = "test_uid",
        userId = "test_uid",
        email = "user@example.com",
        displayName = "مستخدم تجريبي"
    )
) : AccountRepository {
    private val state = MutableStateFlow<UserAccountProfile?>(initialProfile)

    override fun observeAccount(userId: String): Flow<UserAccountProfile?> = state

    override suspend fun ensureAccountInitialized(user: FirebaseUser) = Unit
}

@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [36])
class NavigationAndTouchUiTest {

    @get:Rule
    val composeRule = createComposeRule()

    @OptIn(ExperimentalMaterial3WindowSizeClassApi::class)
    private fun launchAuthenticatedApp(
        onSignOut: (() -> Unit)? = null
    ): GhaddViewModel {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val app = context as Application
        val repo = InMemoryAccountRepository(
            UserAccountProfile(
                id = "test_uid",
                userId = "test_uid",
                email = "user@example.com",
                displayName = "مستخدم غضّ البصر"
            )
        )
        val viewModel = GhaddViewModel(
            application = app,
            currentUserId = "test_uid",
            accountRepository = repo,
            adMobManager = AdMobManager(app)
        )
        val windowSizeClass = WindowSizeClass.calculateFromSize(DpSize(412.dp, 892.dp))

        composeRule.setContent {
            CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Rtl) {
                GhaddAlBasarTheme(darkTheme = true) {
                    GhaddAlBasarApp(
                        viewModel = viewModel,
                        windowSizeClass = windowSizeClass,
                        onSignOut = onSignOut,
                        showSplashInitially = false
                    )
                }
            }
        }
        composeRule.waitForIdle()
        return viewModel
    }

    @Test
    fun bottomNavigationBar_switchesBetweenAllFourPages_andReturnsHome() {
        launchAuthenticatedApp()
        composeRule.onNodeWithTag("home_screen").assertIsDisplayed()

        composeRule.onNodeWithTag("nav_shield").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("protection_screen").assertIsDisplayed()

        composeRule.onNodeWithTag("nav_apps").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("protected_apps_screen").assertIsDisplayed()

        composeRule.onNodeWithTag("nav_settings").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("settings_screen").assertIsDisplayed()

        composeRule.onNodeWithTag("nav_home").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("home_screen").assertIsDisplayed()

        composeRule.onNodeWithTag("nav_settings").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("top_back_to_home").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("home_screen").assertIsDisplayed()
    }

    @Test
    fun horizontalSwipeGesture_navigatesForwardAndBackInRtl() {
        launchAuthenticatedApp()
        composeRule.onNodeWithTag("home_screen").assertIsDisplayed()

        composeRule.onNodeWithTag("main_horizontal_pager").performTouchInput {
            swipeRight()
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("protection_screen").assertIsDisplayed()

        composeRule.onNodeWithTag("main_horizontal_pager").performTouchInput {
            swipeRight()
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("protected_apps_screen").assertIsDisplayed()

        composeRule.onNodeWithTag("main_horizontal_pager").performTouchInput {
            swipeRight()
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("settings_screen").assertIsDisplayed()

        composeRule.onNodeWithTag("main_horizontal_pager").performTouchInput {
            swipeLeft()
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("protected_apps_screen").assertIsDisplayed()

        composeRule.onNodeWithTag("main_horizontal_pager").performTouchInput {
            swipeLeft()
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("protection_screen").assertIsDisplayed()

        composeRule.onNodeWithTag("main_horizontal_pager").performTouchInput {
            swipeLeft()
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("home_screen").assertIsDisplayed()
    }

    @Test
    fun homeActionButtons_andPersonAndBlurControls_respondToClicks() {
        launchAuthenticatedApp()

        composeRule.onNodeWithTag("hero_start_button").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("protection_screen").assertIsDisplayed()
        composeRule.onNodeWithTag("pick_photo_button").assertIsDisplayed()

        composeRule.onNodeWithTag("nav_settings").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("settings_screen").performScrollToNode(hasTestTag("person_filter_women_only"))
        composeRule.onNodeWithTag("person_filter_women_only").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("person_filter_men_only").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("person_filter_women_and_men").performClick()
        composeRule.waitForIdle()

        composeRule.onNodeWithTag("settings_screen").performScrollToNode(hasTestTag("blur_target_eyes_only"))
        composeRule.onNodeWithTag("blur_target_eyes_only").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("blur_target_full_face").performClick()
        composeRule.waitForIdle()

        composeRule.onNodeWithTag("nav_home").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("home_screen").performScrollToNode(hasTestTag("home_action_video"))
        composeRule.onNodeWithTag("home_action_video").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("pick_video_button").assertIsDisplayed()

        composeRule.onNodeWithTag("nav_home").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("home_screen").performScrollToNode(hasTestTag("home_action_apps"))
        composeRule.onNodeWithTag("home_action_apps").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("protected_apps_screen").assertIsDisplayed()
        composeRule.onNodeWithTag("protected_apps_screen")
            .performScrollToNode(hasTestTag("protected_app_card_tiktok"))
        composeRule.onNodeWithText("TikTok").assertIsDisplayed()
    }

    @Test
    fun adSettingsVisibleWithoutSubscriptionUi_andDirectModeHidesSignOutButton() {
        launchAuthenticatedApp(onSignOut = null)

        // Confirm no quota pill, paywall, or on-device APK install button exists
        assertTrue(composeRule.onAllNodesWithTag("top_quota_pill").fetchSemanticsNodes().isEmpty())
        assertTrue(composeRule.onAllNodesWithTag("download_apk_button").fetchSemanticsNodes().isEmpty())

        // Verify Ad Settings card & switch, local mode card, no APK install card, and no sign-out button
        composeRule.onNodeWithTag("nav_settings").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("account_settings_card").assertIsDisplayed()
        assertTrue(composeRule.onAllNodesWithTag("sign_out_button").fetchSemanticsNodes().isEmpty())

        composeRule.onNodeWithTag("settings_screen").performScrollToNode(hasTestTag("ad_non_personalized_switch"))
        composeRule.onNodeWithTag("ad_non_personalized_switch").performClick()
        composeRule.waitForIdle()

        composeRule.onNodeWithTag("settings_screen").performScrollToNode(hasTestTag("ios_ipados_support_card"))
        composeRule.onNodeWithTag("ios_ipados_support_card").assertIsDisplayed()
        composeRule.onNodeWithText("نطاق الدعم على iPhone و iPad").assertIsDisplayed()

        assertTrue(composeRule.onAllNodesWithTag("settings_download_apk_button").fetchSemanticsNodes().isEmpty())
    }

    @Test
    fun aiPrecisionObservationControls_renderWithDefaultsAndRespondToClicks() {
        val viewModel = launchAuthenticatedApp()

        composeRule.onNodeWithTag("nav_settings").performClick()
        composeRule.waitForIdle()

        composeRule.onNodeWithTag("ai_observation_human_precision")
            .performScrollTo()
            .assertIsDisplayed()
        composeRule.onNodeWithText("دقة وملاحظة الذكاء الاصطناعي").assertIsDisplayed()
        composeRule.onNodeWithText("رؤية بشرية دقيقة (فقط الهدف)").assertIsDisplayed()

        composeRule.onNodeWithTag("confidence_threshold_slider")
            .performScrollTo()
            .assertIsDisplayed()
        composeRule.onNodeWithText("عتبة الثقة").assertIsDisplayed()

        composeRule.onNodeWithTag("immediate_clear_switch")
            .performScrollTo()
            .assertIsDisplayed()
        composeRule.onNodeWithText("إلغاء فوري عند غياب الهدف").assertIsDisplayed()

        // Switch observation level and toggle immediate clear switch cleanly
        composeRule.onNodeWithTag("ai_observation_balanced_audit")
            .performScrollTo()
            .assertIsDisplayed()
            .performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            org.robolectric.Shadows.shadowOf(android.os.Looper.getMainLooper()).idle()
            viewModel.settings.value.aiObservationLevel == com.example.domain.model.AiObservationLevel.BALANCED_AUDIT
        }
        composeRule.onNodeWithTag("ai_observation_balanced_audit").assertIsSelected()

        composeRule.onNodeWithTag("ai_observation_human_precision")
            .performScrollTo()
            .assertIsDisplayed()
            .performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            org.robolectric.Shadows.shadowOf(android.os.Looper.getMainLooper()).idle()
            viewModel.settings.value.aiObservationLevel == com.example.domain.model.AiObservationLevel.HUMAN_PRECISION
        }
        composeRule.onNodeWithTag("ai_observation_human_precision").assertIsSelected()

        composeRule.onNodeWithTag("immediate_clear_switch")
            .performScrollTo()
            .assertIsDisplayed()
            .performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            org.robolectric.Shadows.shadowOf(android.os.Looper.getMainLooper()).idle()
            !viewModel.settings.value.immediateClearOnAbsence
        }

        composeRule.onNodeWithTag("immediate_clear_switch")
            .performScrollTo()
            .performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            org.robolectric.Shadows.shadowOf(android.os.Looper.getMainLooper()).idle()
            viewModel.settings.value.immediateClearOnAbsence
        }
    }

    @Test
    fun imageModeLimbBlurSwitches_appearOnlyInPhotoMode_andUpdateSettingsState() {
        val viewModel = launchAuthenticatedApp()

        // Navigate directly to Photo Mode in Shield Media Studio
        composeRule.onNodeWithTag("hero_start_button").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("protection_screen").assertIsDisplayed()
        composeRule.onNodeWithTag("pick_photo_button").assertIsDisplayed()

        // Scroll to Image Mode Limb Blur section and verify both switches are rendered and enabled by default
        composeRule.onNodeWithTag("photo_studio_list")
            .performScrollToNode(hasTestTag("image_limb_blur_section"))
        composeRule.onNodeWithTag("image_limb_blur_section").assertIsDisplayed()

        composeRule.onNodeWithTag("photo_studio_list")
            .performScrollToNode(hasTestTag("image_blur_hands_switch"))
        composeRule.onNodeWithTag("image_blur_hands_switch")
            .assertIsDisplayed()
            .performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            org.robolectric.Shadows.shadowOf(android.os.Looper.getMainLooper()).idle()
            !viewModel.settings.value.blurImageHands
        }

        composeRule.onNodeWithTag("photo_studio_list")
            .performScrollToNode(hasTestTag("image_blur_legs_switch"))
        composeRule.onNodeWithTag("image_blur_legs_switch")
            .assertIsDisplayed()
            .performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            org.robolectric.Shadows.shadowOf(android.os.Looper.getMainLooper()).idle()
            !viewModel.settings.value.blurImageLegs
        }

        // Toggle back on cleanly
        composeRule.onNodeWithTag("image_blur_hands_switch").performClick()
        composeRule.onNodeWithTag("image_blur_legs_switch").performClick()
        composeRule.waitUntil(timeoutMillis = 5_000L) {
            org.robolectric.Shadows.shadowOf(android.os.Looper.getMainLooper()).idle()
            viewModel.settings.value.blurImageHands && viewModel.settings.value.blurImageLegs
        }

        // Switch to Video Mode -> Image Mode limb section must NOT be rendered in Video Mode
        composeRule.onNodeWithTag("video_mode_tab").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("pick_video_button").assertIsDisplayed()
        assertTrue(composeRule.onAllNodesWithTag("image_limb_blur_section").fetchSemanticsNodes().isEmpty())
    }

    @Test
    fun mediaMode_showsInMemoryOnlyBadgeAndLiveCamera_withoutSaveOrShareDiskButtons() {
        launchAuthenticatedApp()

        composeRule.onNodeWithTag("hero_start_button").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("media_studio_screen").assertIsDisplayed()
        composeRule.onNodeWithTag("pick_photo_button").assertIsDisplayed()
        composeRule.onNodeWithTag("take_photo_button")
            .assertIsDisplayed()
            .assertTextContains("التقاط صور")
        composeRule.onNodeWithTag("in_memory_only_badge")
            .performScrollTo()
            .assertIsDisplayed()

        // Zero photo/video save, share, or export buttons must exist in Photo Mode
        assertTrue(composeRule.onAllNodesWithTag("save_photo_button").fetchSemanticsNodes().isEmpty())
        assertTrue(composeRule.onAllNodesWithTag("share_photo_button").fetchSemanticsNodes().isEmpty())
        assertTrue(composeRule.onAllNodesWithTag("save_video_button").fetchSemanticsNodes().isEmpty())
        assertTrue(composeRule.onAllNodesWithTag("share_video_button").fetchSemanticsNodes().isEmpty())
        assertTrue(composeRule.onAllNodesWithTag("start_video_blur_button").fetchSemanticsNodes().isEmpty())

        // Switch to Video Mode -> in-memory badge present, zero save/share/export buttons
        composeRule.onNodeWithTag("video_mode_tab").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("pick_video_button").assertIsDisplayed()
        composeRule.onNodeWithTag("in_memory_only_badge")
            .performScrollTo()
            .assertIsDisplayed()
        assertTrue(composeRule.onAllNodesWithTag("save_video_button").fetchSemanticsNodes().isEmpty())
        assertTrue(composeRule.onAllNodesWithTag("share_video_button").fetchSemanticsNodes().isEmpty())
        assertTrue(composeRule.onAllNodesWithTag("start_video_blur_button").fetchSemanticsNodes().isEmpty())
    }

    @Test
    fun savePhotoAndSaveVideoButtons_requireConfirmationAndTriggerCallbacks() {
        var saveImageCalls = 0
        var startAndSaveVideoCalls = 0
        val dummyBmp = android.graphics.Bitmap.createBitmap(64, 64, android.graphics.Bitmap.Config.ARGB_8888)
        val readyImage = com.example.domain.model.ImageStudioState.Ready(
            sourceUriString = "content://test/photo.jpg",
            originalBitmap = dummyBmp,
            blurredBitmap = dummyBmp,
            detection = com.example.domain.model.DetectionMaskResult(
                maskBitmap = null,
                faceBounds = emptyList(),
                personCoveragePercent = 0,
                detectedFacesCount = 1,
                processingTimeMs = 5L
            ),
            savedSuccessfully = false
        )
        val selectedVideo = com.example.domain.model.VideoStudioState.Selected(
            sourceUriString = "content://test/video.mp4",
            durationMs = 4000L,
            width = 640,
            height = 480
        )

        var studioMode by androidx.compose.runtime.mutableStateOf(com.example.ui.screens.StudioMode.PHOTO)
        composeRule.setContent {
            CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Rtl) {
                GhaddAlBasarTheme(darkTheme = true) {
                    com.example.ui.screens.MediaStudioScreen(
                        selectedMode = studioMode,
                        onModeChange = { studioMode = it },
                        settings = com.example.domain.model.AppSettings(),
                        imageState = readyImage,
                        videoState = selectedVideo,
                        liveVideoRegions = emptyList(),
                        liveVideoOverlayBitmap = null,
                        isExpandedScreen = false,
                        onImageSelected = {},
                        onSaveImage = { saveImageCalls++ },
                        onVideoSelected = {},
                        onScanLiveVideoFrame = { it.recycle() },
                        onResetLiveVideoTracking = {},
                        onStartVideoBlur = { startAndSaveVideoCalls++ },
                        onBlurStyleChange = {},
                        onBlurTargetChange = {},
                        onPersonFilterChange = {},
                        onBlurIntensityChange = {}
                    )
                }
            }
        }
        composeRule.waitForIdle()

        // Photo mode: clicking save opens confirmation dialog first (never auto-saves)
        composeRule.onNodeWithTag("save_image_button")
            .performScrollTo()
            .assertIsDisplayed()
            .performClick()
        composeRule.waitForIdle()
        assertEquals(0, saveImageCalls)
        composeRule.onNodeWithTag("confirm_save_image_dialog").assertIsDisplayed()
        composeRule.onNodeWithTag("confirm_save_image_button").performClick()
        composeRule.waitForIdle()
        assertEquals(1, saveImageCalls)

        // Video mode: clicking save opens confirmation dialog before export & gallery save
        composeRule.onNodeWithTag("video_mode_tab").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("save_video_button")
            .performScrollTo()
            .assertIsDisplayed()
            .performClick()
        composeRule.waitForIdle()
        assertEquals(0, startAndSaveVideoCalls)
        composeRule.onNodeWithTag("confirm_save_video_dialog").assertIsDisplayed()
        composeRule.onNodeWithTag("confirm_save_video_button").performClick()
        composeRule.waitForIdle()
        assertEquals(1, startAndSaveVideoCalls)
    }

    @Test
    fun cameraCapturePreview_showsRetakeAndExplicitSaveWithoutAutoSaving() {
        var saveImageCalls = 0
        var clearCalls = 0
        val dummyBmp = android.graphics.Bitmap.createBitmap(64, 64, android.graphics.Bitmap.Config.ARGB_8888)
        val capturedReady = com.example.domain.model.ImageStudioState.Ready(
            sourceUriString = "memory://camera_capture_123",
            originalBitmap = dummyBmp,
            blurredBitmap = dummyBmp,
            detection = com.example.domain.model.DetectionMaskResult(
                maskBitmap = null,
                faceBounds = emptyList(),
                personCoveragePercent = 0,
                detectedFacesCount = 1,
                processingTimeMs = 4L
            ),
            savedSuccessfully = false,
            isCameraCapture = true
        )

        composeRule.setContent {
            CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Rtl) {
                GhaddAlBasarTheme(darkTheme = true) {
                    com.example.ui.screens.MediaStudioScreen(
                        selectedMode = com.example.ui.screens.StudioMode.PHOTO,
                        onModeChange = {},
                        settings = com.example.domain.model.AppSettings(),
                        imageState = capturedReady,
                        videoState = com.example.domain.model.VideoStudioState.Empty,
                        liveVideoRegions = emptyList(),
                        liveVideoOverlayBitmap = null,
                        isExpandedScreen = false,
                        onImageSelected = {},
                        onClearImagePreview = { clearCalls++ },
                        onSaveImage = { saveImageCalls++ },
                        onVideoSelected = {},
                        onScanLiveVideoFrame = { it.recycle() },
                        onResetLiveVideoTracking = {},
                        onBlurStyleChange = {},
                        onBlurTargetChange = {},
                        onPersonFilterChange = {},
                        onBlurIntensityChange = {}
                    )
                }
            }
        }
        composeRule.waitForIdle()

        // Must stay strictly in-memory without calling save until user confirms
        assertEquals(0, saveImageCalls)

        composeRule.onNodeWithTag("retake_camera_photo_button")
            .performScrollTo()
            .assertIsDisplayed()
            .performClick()
        composeRule.waitForIdle()
        assertEquals(1, clearCalls)
        assertEquals(0, saveImageCalls)

        composeRule.onNodeWithTag("save_image_button")
            .performScrollTo()
            .assertIsDisplayed()
            .performClick()
        composeRule.waitForIdle()
        assertEquals(0, saveImageCalls)
        composeRule.onNodeWithTag("confirm_save_image_dialog").assertIsDisplayed()
        composeRule.onNodeWithTag("confirm_save_image_button").performClick()
        composeRule.waitForIdle()
        assertEquals(1, saveImageCalls)
    }

    @Test
    fun videoExport_neverAppearsInPhotoMode_andAutoBlurStrengthToggleWorks() {
        val dummyBmp = android.graphics.Bitmap.createBitmap(64, 64, android.graphics.Bitmap.Config.ARGB_8888)
        val readyImage = com.example.domain.model.ImageStudioState.Ready(
            sourceUriString = "content://test/photo.jpg",
            originalBitmap = dummyBmp,
            blurredBitmap = dummyBmp,
            detection = com.example.domain.model.DetectionMaskResult(
                maskBitmap = null,
                faceBounds = emptyList(),
                personCoveragePercent = 0,
                detectedFacesCount = 1,
                processingTimeMs = 5L
            ),
            savedSuccessfully = false
        )
        val selectedVideo = com.example.domain.model.VideoStudioState.Selected(
            sourceUriString = "content://test/video.mp4",
            durationMs = 5000L,
            width = 640,
            height = 480
        )

        var studioMode by androidx.compose.runtime.mutableStateOf(com.example.ui.screens.StudioMode.PHOTO)
        var aiAutoStrength by androidx.compose.runtime.mutableStateOf(true)
        var blurIntensity by androidx.compose.runtime.mutableStateOf(0.78f)
        composeRule.setContent {
            CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Rtl) {
                GhaddAlBasarTheme(darkTheme = true) {
                    com.example.ui.screens.MediaStudioScreen(
                        selectedMode = studioMode,
                        onModeChange = { studioMode = it },
                        settings = com.example.domain.model.AppSettings(
                            blurIntensity = blurIntensity,
                            aiAutoBlurStrength = aiAutoStrength
                        ),
                        imageState = readyImage,
                        videoState = selectedVideo,
                        liveVideoRegions = emptyList(),
                        liveVideoOverlayBitmap = null,
                        isExpandedScreen = false,
                        onImageSelected = {},
                        onSaveImage = {},
                        onVideoSelected = {},
                        onScanLiveVideoFrame = { it.recycle() },
                        onResetLiveVideoTracking = {},
                        onStartVideoBlur = {},
                        onBlurStyleChange = {},
                        onBlurTargetChange = {},
                        onPersonFilterChange = {},
                        onBlurIntensityChange = {
                            blurIntensity = it
                            aiAutoStrength = false
                        },
                        onAiAutoBlurStrengthChange = { aiAutoStrength = it }
                    )
                }
            }
        }
        composeRule.waitForIdle()

        // Photo mode: even though selectedVideo is Selected, video export button/dialog must NOT appear
        composeRule.onNodeWithTag("save_image_button").performScrollTo().assertIsDisplayed()
        assertTrue(composeRule.onAllNodesWithTag("save_video_button").fetchSemanticsNodes().isEmpty())
        assertTrue(composeRule.onAllNodesWithTag("record_video_button").fetchSemanticsNodes().isEmpty())
        assertTrue(composeRule.onAllNodesWithTag("confirm_save_video_dialog").fetchSemanticsNodes().isEmpty())

        // Toggle AI Auto Blur Strength switch off and back on
        composeRule.onNodeWithTag("photo_studio_list")
            .performScrollToNode(hasTestTag("ai_auto_blur_strength_switch"))
        composeRule.onNodeWithTag("ai_auto_blur_strength_switch")
            .assertIsDisplayed()
            .performClick()
        composeRule.waitForIdle()
        assertTrue(!aiAutoStrength)
        composeRule.onNodeWithTag("ai_auto_blur_strength_switch").performClick()
        composeRule.waitForIdle()
        assertTrue(aiAutoStrength)

        // Switch to Video mode -> pick_video, record_video, and save_video_button (تصدير الفيديو) appear
        composeRule.onNodeWithTag("video_mode_tab").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("pick_video_button").assertIsDisplayed()
        composeRule.onNodeWithTag("record_video_button").assertIsDisplayed()
        composeRule.onNodeWithTag("save_video_button").performScrollTo().assertIsDisplayed().performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("confirm_save_video_dialog").assertIsDisplayed()

        // Switching back to Photo mode immediately hides video export dialog and CTA
        composeRule.onNodeWithTag("photo_mode_tab").performClick()
        composeRule.waitForIdle()
        assertTrue(composeRule.onAllNodesWithTag("save_video_button").fetchSemanticsNodes().isEmpty())
        assertTrue(composeRule.onAllNodesWithTag("confirm_save_video_dialog").fetchSemanticsNodes().isEmpty())
    }

    @Test
    fun unityAds_hasNoBannerBar_andExitOrStopNeverBlocksWhenOffline() {
        val viewModel = launchAuthenticatedApp()

        assertTrue(composeRule.onAllNodesWithTag("unity_banner_ad_container").fetchSemanticsNodes().isEmpty())
        assertTrue(composeRule.onAllNodesWithTag("unity_banner_ad_view").fetchSemanticsNodes().isEmpty())

        var exitedSmoothly = false
        viewModel.exitAppWithInterstitialIfReady(activity = null) {
            exitedSmoothly = true
        }
        assertTrue(exitedSmoothly)

        viewModel.stopShieldAndShowAdIfReady(activity = null)
    }
}


