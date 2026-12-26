package com.example.ui.components

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import kotlin.math.max

/**
 * Stable multi-line wrapping row built on core [Layout] with RTL-aware [placeRelative].
 * Avoids binary signature changes in experimental `FlowRow` across Compose 1.7.x / 1.9.x.
 */
@Composable
fun ChipWrapRow(
    modifier: Modifier = Modifier,
    horizontalSpacing: Dp = 8.dp,
    verticalSpacing: Dp = 8.dp,
    content: @Composable () -> Unit
) {
    Layout(
        content = content,
        modifier = modifier
    ) { measurables, constraints ->
        val hGap = horizontalSpacing.roundToPx()
        val vGap = verticalSpacing.roundToPx()
        val maxWidth = constraints.maxWidth
        val childConstraints = constraints.copy(minWidth = 0, minHeight = 0)

        data class PlacedItem(val x: Int, val y: Int, val width: Int, val height: Int)

        val placeables = measurables.map { it.measure(childConstraints) }
        val positions = ArrayList<PlacedItem>(placeables.size)

        var cursorX = 0
        var cursorY = 0
        var rowHeight = 0
        var widestRow = 0

        for (p in placeables) {
            if (cursorX > 0 && cursorX + p.width > maxWidth) {
                widestRow = max(widestRow, cursorX - hGap)
                cursorX = 0
                cursorY += rowHeight + vGap
                rowHeight = 0
            }
            positions.add(PlacedItem(cursorX, cursorY, p.width, p.height))
            cursorX += p.width + hGap
            rowHeight = max(rowHeight, p.height)
        }
        if (cursorX > 0) {
            widestRow = max(widestRow, cursorX - hGap)
        }
        val totalWidth = widestRow.coerceIn(constraints.minWidth, maxWidth)
        val totalHeight = (cursorY + rowHeight).coerceIn(constraints.minHeight, constraints.maxHeight)

        layout(totalWidth, totalHeight) {
            for (i in placeables.indices) {
                val pos = positions[i]
                placeables[i].placeRelative(pos.x, pos.y)
            }
        }
    }
}
