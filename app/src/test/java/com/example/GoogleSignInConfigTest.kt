package com.example

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class GoogleSignInConfigTest {

    private fun locateFile(relativeFromApp: String): File {
        val candidates = listOf(
            File(relativeFromApp),
            File("app", relativeFromApp)
        )
        return candidates.firstOrNull { it.isFile }
            ?: error("Could not locate $relativeFromApp from working dir ${File(".").absolutePath}")
    }

    @Test
    fun googleServicesJson_matchesPackageAndContainsValidWebClient() {
        val jsonText = locateFile("google-services.json").readText(Charsets.UTF_8)

        assertEquals("com.aistudio.ghaddalbasar.khfpzm", BuildConfig.APPLICATION_ID)
        assertTrue(
            "google-services.json must match applicationId",
            jsonText.contains(""""package_name": "com.aistudio.ghaddalbasar.khfpzm"""")
        )

        val oauthEntryRegex = Regex(
            """\{\s*"client_id":\s*"([^"]+)"\s*,\s*"client_type":\s*(\d+)""",
            setOf(RegexOption.MULTILINE, RegexOption.DOT_MATCHES_ALL)
        )
        val matches = oauthEntryRegex.findAll(jsonText).toList()

        val androidClientId = matches
            .firstOrNull { it.groupValues[2] == "1" }
            ?.groupValues?.get(1)
        val webClientId = matches
            .firstOrNull { it.groupValues[2] == "3" }
            ?.groupValues?.get(1)

        assertTrue("Missing Android OAuth client (client_type=1)", !androidClientId.isNullOrBlank())
        assertTrue(
            "Missing Web OAuth client (client_type=3) for default_web_client_id",
            !webClientId.isNullOrBlank() && webClientId.endsWith(".apps.googleusercontent.com")
        )
        assertNotEquals(
            "Web Client ID must not match Android Client ID",
            androidClientId,
            webClientId
        )

        val generatedValues = File("build/generated/res/processDebugGoogleServices/values/values.xml")
            .takeIf { it.isFile }
            ?: File("app/build/generated/res/processDebugGoogleServices/values/values.xml")
                .takeIf { it.isFile }
        assertTrue("Generated Google Services values.xml should exist", generatedValues != null)
        val xml = generatedValues!!.readText(Charsets.UTF_8)
        assertTrue(
            "Generated values.xml must contain default_web_client_id matching client_type=3",
            xml.contains("""name="default_web_client_id" translatable="false">$webClientId</string>""")
        )
    }
}
