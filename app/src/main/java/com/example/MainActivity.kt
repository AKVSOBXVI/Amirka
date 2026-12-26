package com.example

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import com.example.ui.GhaddAlBasarApp
import com.example.ui.GhaddViewModel
import com.example.ui.theme.GhaddAlBasarTheme

class MainActivity : ComponentActivity() {
    private val viewModel: GhaddViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            GhaddAlBasarTheme {
                GhaddAlBasarApp(viewModel = viewModel)
            }
        }
    }
}
