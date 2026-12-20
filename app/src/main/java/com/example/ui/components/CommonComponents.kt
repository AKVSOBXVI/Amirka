package com.example.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoFixHigh
import androidx.compose.material.icons.rounded.BlurOn
import androidx.compose.material.icons.rounded.DarkMode
import androidx.compose.material.icons.rounded.Face
import androidx.compose.material.icons.rounded.GridView
import androidx.compose.material.icons.rounded.Groups
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.Man
import androidx.compose.material.icons.rounded.Person
import androidx.compose.material.icons.rounded.RemoveRedEye
import androidx.compose.material.icons.rounded.Shield
import androidx.compose.material.icons.rounded.VisibilityOff
import androidx.compose.material.icons.rounded.Woman
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.layout.Placeable
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.domain.model.AiObservationLevel
import com.example.domain.model.AppSettings
import com.example.domain.model.BlurStyle
import com.example.domain.model.BlurTarget
import com.example.domain.model.PersonFilter
import com.example.ui.theme.GhaddTheme
import kotlin.math.roundToInt

/**
 * Resolution-independent vector Eye + Shield emblem representing "غضّ البصر".
 */
@Composable
fun GhaddShieldEyeEmblem(
    modifier: Modifier = Modifier,
    isActive: Boolean = true,
    showGlow: Boolean = true
) {
    val tokens = GhaddTheme.tokens
    val primaryGlow = tokens.glowEmerald
    val goldAccent = MaterialTheme.colorScheme.tertiary
    val shieldStart = if (isActive) tokens.heroCardStart else MaterialTheme.colorScheme.surfaceContainerHigh
    val shieldEnd = if (isActive) tokens.heroCardEnd else MaterialTheme.colorScheme.surfaceContainer

    Canvas(modifier = modifier) {
        val w = size.width
        val h = size.height
        val cx = w / 2f
        val cy = h / 2f
        val minDim = minOf(w, h)

        if (showGlow) {
            drawCircle(
                brush = Brush.radialGradient(
                    colors = listOf(
                        primaryGlow.copy(alpha = if (isActive) 0.34f else 0.16f),
                        Color.Transparent
                    ),
                    center = Offset(cx, cy),
                    radius = minDim * 0.62f
                ),
                radius = minDim * 0.62f,
                center = Offset(cx, cy)
            )
        }

        val shieldPath = Path().apply {
            val topY = h * 0.08f
            val shoulderY = h * 0.22f
            val midY = h * 0.56f
            val bottomY = h * 0.92f
            val leftX = w * 0.16f
            val rightX = w * 0.84f

            moveTo(cx, topY)
            cubicTo(cx + w * 0.14f, topY + h * 0.06f, rightX - w * 0.08f, shoulderY, rightX, shoulderY)
            lineTo(rightX, midY)
            cubicTo(rightX, h * 0.74f, cx + w * 0.12f, h * 0.86f, cx, bottomY)
            cubicTo(cx - w * 0.12f, h * 0.86f, leftX, h * 0.74f, leftX, midY)
            lineTo(leftX, shoulderY)
            cubicTo(leftX + w * 0.08f, shoulderY, cx - w * 0.14f, topY + h * 0.06f, cx, topY)
            close()
        }

        drawPath(
            path = shieldPath,
            brush = Brush.verticalGradient(
                colors = listOf(shieldStart, shieldEnd),
                startY = h * 0.08f,
                endY = h * 0.92f
            )
        )

        drawPath(
            path = shieldPath,
            brush = Brush.linearGradient(
                colors = listOf(
                    primaryGlow.copy(alpha = 0.95f),
                    goldAccent.copy(alpha = 0.72f),
                    primaryGlow.copy(alpha = 0.55f)
                ),
                start = Offset(w * 0.16f, h * 0.10f),
                end = Offset(w * 0.84f, h * 0.90f)
            ),
            style = Stroke(
                width = (minDim * 0.055f).coerceAtLeast(1.8f),
                cap = StrokeCap.Round,
                join = StrokeJoin.Round
            )
        )

        val eyeCy = h * 0.49f
        val eyeLeft = w * 0.28f
        val eyeRight = w * 0.72f
        val eyeArch = h * 0.14f

        val eyePath = Path().apply {
            moveTo(eyeLeft, eyeCy)
            quadraticTo(cx, eyeCy - eyeArch, eyeRight, eyeCy)
            quadraticTo(cx, eyeCy + eyeArch, eyeLeft, eyeCy)
            close()
        }

        drawPath(path = eyePath, color = primaryGlow.copy(alpha = 0.16f))
        drawPath(
            path = eyePath,
            color = primaryGlow,
            style = Stroke(
                width = (minDim * 0.045f).coerceAtLeast(1.6f),
                cap = StrokeCap.Round,
                join = StrokeJoin.Round
            )
        )

        val irisRadius = minDim * 0.095f
        drawCircle(
            color = goldAccent.copy(alpha = 0.92f),
            radius = irisRadius,
            center = Offset(cx, eyeCy),
            style = Stroke(width = (minDim * 0.036f).coerceAtLeast(1.3f))
        )
        drawCircle(
            color = primaryGlow,
            radius = irisRadius * 0.42f,
            center = Offset(cx, eyeCy)
        )

        drawLine(
            color = Color.White.copy(alpha = 0.92f),
            start = Offset(w * 0.34f, h * 0.62f),
            end = Offset(w * 0.66f, h * 0.36f),
            strokeWidth = (minDim * 0.042f).coerceAtLeast(1.5f),
            cap = StrokeCap.Round
        )
    }
}

/**
 * Soft-cornered luxury emerald glass card with subtle border highlight & elevation shadow.
 */
@Composable
fun EmeraldCardSurface(
    modifier: Modifier = Modifier,
    shape: RoundedCornerShape = RoundedCornerShape(24.dp),
    containerColor: Color = MaterialTheme.colorScheme.surfaceContainerLow,
    highlighted: Boolean = false,
    onClick: (() -> Unit)? = null,
    content: @Composable ColumnScope.() -> Unit
) {
    val tokens = GhaddTheme.tokens
    val borderBrush = Brush.linearGradient(
        colors = if (highlighted) {
            listOf(
                tokens.borderHighlight.copy(alpha = 0.55f),
                tokens.borderMuted.copy(alpha = 0.65f)
            )
        } else {
            listOf(
                tokens.borderHighlight.copy(alpha = if (tokens.isDark) 0.22f else 0.18f),
                tokens.borderMuted.copy(alpha = if (tokens.isDark) 0.55f else 0.45f)
            )
        }
    )

    val cardModifier = modifier
        .shadow(
            elevation = if (highlighted) 10.dp else 4.dp,
            shape = shape,
            ambientColor = tokens.shadowTint,
            spotColor = tokens.glowEmerald.copy(alpha = if (highlighted) 0.28f else 0.12f)
        )

    if (onClick != null) {
        Surface(
            onClick = onClick,
            modifier = cardModifier.minimumInteractiveComponentSize(),
            shape = shape,
            color = containerColor,
            border = BorderStroke(1.dp, borderBrush)
        ) {
            Column(content = content)
        }
    } else {
        Surface(
            modifier = cardModifier,
            shape = shape,
            color = containerColor,
            border = BorderStroke(1.dp, borderBrush)
        ) {
            Column(content = content)
        }
    }
}

/**
 * Sleek, compact emerald pill CTA button preserving accessible 48dp touch targets.
 */
@Composable
fun CompactEmeraldCtaButton(
    text: String,
    icon: ImageVector,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    isDanger: Boolean = false,
    enabled: Boolean = true
) {
    val tokens = GhaddTheme.tokens
    val shape = RoundedCornerShape(50)
    val gradientBrush = if (isDanger) {
        Brush.horizontalGradient(
            colors = listOf(
                MaterialTheme.colorScheme.error,
                MaterialTheme.colorScheme.error.copy(alpha = 0.85f)
            )
        )
    } else {
        Brush.horizontalGradient(
            colors = listOf(tokens.ctaStart, tokens.ctaEnd)
        )
    }
    val textColor = if (isDanger) MaterialTheme.colorScheme.onError else tokens.ctaContent

    Button(
        onClick = onClick,
        enabled = enabled,
        shape = shape,
        contentPadding = PaddingValues(horizontal = 18.dp, vertical = 10.dp),
        colors = ButtonDefaults.buttonColors(
            containerColor = Color.Transparent,
            contentColor = textColor,
            disabledContainerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            disabledContentColor = MaterialTheme.colorScheme.onSurfaceVariant
        ),
        elevation = ButtonDefaults.buttonElevation(
            defaultElevation = 4.dp,
            pressedElevation = 1.dp
        ),
        modifier = modifier
            .heightIn(min = 48.dp)
            .minimumInteractiveComponentSize()
            .shadow(
                elevation = 8.dp,
                shape = shape,
                ambientColor = tokens.glowEmerald.copy(alpha = 0.28f),
                spotColor = tokens.glowEmerald.copy(alpha = 0.36f)
            )
            .clip(shape)
            .background(brush = gradientBrush)
    ) {
        Icon(
            imageVector = icon,
            contentDescription = null,
            modifier = Modifier.size(18.dp)
        )
        Spacer(modifier = Modifier.width(8.dp))
        Text(
            text = text,
            style = MaterialTheme.typography.labelLarge,
            fontWeight = FontWeight.Bold,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
    }
}

@Composable
fun EmeraldGlowCtaButton(
    text: String,
    icon: ImageVector,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    minHeight: Dp = 48.dp,
    enabled: Boolean = true
) {
    CompactEmeraldCtaButton(
        text = text,
        icon = icon,
        onClick = onClick,
        modifier = modifier.heightIn(min = minHeight),
        enabled = enabled
    )
}

@Composable
fun PrivacyBadgePill(
    text: String,
    modifier: Modifier = Modifier
) {
    val tokens = GhaddTheme.tokens
    Surface(
        modifier = modifier,
        shape = RoundedCornerShape(50),
        color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.72f),
        contentColor = MaterialTheme.colorScheme.onPrimaryContainer,
        border = BorderStroke(1.dp, tokens.borderHighlight.copy(alpha = 0.32f))
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Icon(
                imageVector = Icons.Rounded.Lock,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.primary,
                modifier = Modifier.size(14.dp)
            )
            Text(
                text = text,
                style = MaterialTheme.typography.labelMedium,
                fontWeight = FontWeight.SemiBold
            )
        }
    }
}

@Composable
fun WrappingFlowRow(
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
        val maxWidth = if (constraints.hasBoundedWidth) constraints.maxWidth else Int.MAX_VALUE
        val childConstraints = constraints.copy(minWidth = 0, minHeight = 0)

        val rows = mutableListOf<MutableList<Placeable>>()
        val rowWidths = mutableListOf<Int>()
        val rowHeights = mutableListOf<Int>()

        var currentRow = mutableListOf<Placeable>()
        var currentRowWidth = 0
        var currentRowHeight = 0

        for (measurable in measurables) {
            val placeable = measurable.measure(childConstraints)
            val neededWidth = if (currentRow.isEmpty()) placeable.width else currentRowWidth + hGap + placeable.width
            if (currentRow.isNotEmpty() && neededWidth > maxWidth) {
                rows.add(currentRow)
                rowWidths.add(currentRowWidth)
                rowHeights.add(currentRowHeight)
                currentRow = mutableListOf(placeable)
                currentRowWidth = placeable.width
                currentRowHeight = placeable.height
            } else {
                currentRow.add(placeable)
                currentRowWidth = neededWidth
                currentRowHeight = maxOf(currentRowHeight, placeable.height)
            }
        }
        if (currentRow.isNotEmpty()) {
            rows.add(currentRow)
            rowWidths.add(currentRowWidth)
            rowHeights.add(currentRowHeight)
        }

        val totalWidth = (rowWidths.maxOrNull() ?: 0).coerceIn(constraints.minWidth, constraints.maxWidth)
        val rawHeight = if (rowHeights.isEmpty()) {
            0
        } else {
            rowHeights.sum() + vGap * (rowHeights.size - 1)
        }
        val totalHeight = rawHeight.coerceIn(constraints.minHeight, constraints.maxHeight)

        layout(totalWidth, totalHeight) {
            var y = 0
            rows.forEachIndexed { rowIndex, row ->
                var x = 0
                val rHeight = rowHeights[rowIndex]
                for (placeable in row) {
                    val yOffset = (rHeight - placeable.height) / 2
                    placeable.placeRelative(x = x, y = y + yOffset)
                    x += placeable.width + hGap
                }
                y += rHeight + vGap
            }
        }
    }
}

@Composable
fun BlurControlsCard(
    blurStyle: BlurStyle,
    blurTarget: BlurTarget,
    personFilter: PersonFilter,
    blurIntensity: Float,
    onBlurStyleChange: (BlurStyle) -> Unit,
    onBlurTargetChange: (BlurTarget) -> Unit,
    onPersonFilterChange: (PersonFilter) -> Unit,
    onBlurIntensityChange: (Float) -> Unit,
    grayscaleBlur: Boolean = false,
    onGrayscaleBlurChange: (Boolean) -> Unit = {},
    aiObservationLevel: AiObservationLevel = AiObservationLevel.HUMAN_PRECISION,
    onAiObservationLevelChange: (AiObservationLevel) -> Unit = {},
    confidenceThreshold: Float = AppSettings.DEFAULT_CONFIDENCE_THRESHOLD,
    onConfidenceThresholdChange: (Float) -> Unit = {},
    immediateClearOnAbsence: Boolean = true,
    onImmediateClearOnAbsenceChange: (Boolean) -> Unit = {},
    showImageLimbOptions: Boolean = false,
    blurImageHands: Boolean = true,
    onBlurImageHandsChange: (Boolean) -> Unit = {},
    blurImageLegs: Boolean = true,
    onBlurImageLegsChange: (Boolean) -> Unit = {},
    aiAutoBlurStrength: Boolean = true,
    onAiAutoBlurStrengthChange: (Boolean) -> Unit = {},
    showTrackingIndicator: Boolean = false,
    onShowTrackingIndicatorChange: (Boolean) -> Unit = {},
    modifier: Modifier = Modifier
) {
    EmeraldCardSurface(modifier = modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(18.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            Text(
                text = "ضبط التمويه الذكي",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
                color = MaterialTheme.colorScheme.onSurface
            )

            // Person Selection Filter (Women Only / Men Only / Women & Men)
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(
                    text = stringResource(R.string.person_filter_title),
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                WrappingFlowRow(
                    horizontalSpacing = 8.dp,
                    verticalSpacing = 8.dp
                ) {
                    PersonFilter.entries.forEach { filter ->
                        val icon = when (filter) {
                            PersonFilter.WOMEN_ONLY -> Icons.Rounded.Woman
                            PersonFilter.MEN_ONLY -> Icons.Rounded.Man
                            PersonFilter.WOMEN_AND_MEN -> Icons.Rounded.Groups
                        }
                        val selected = personFilter == filter
                        FilterChip(
                            selected = selected,
                            onClick = { onPersonFilterChange(filter) },
                            modifier = Modifier
                                .minimumInteractiveComponentSize()
                                .testTag("person_filter_${filter.name.lowercase()}"),
                            label = { Text(filter.titleAr) },
                            leadingIcon = {
                                Icon(
                                    imageVector = icon,
                                    contentDescription = null,
                                    modifier = Modifier.size(18.dp)
                                )
                            },
                            border = FilterChipDefaults.filterChipBorder(
                                enabled = true,
                                selected = selected,
                                borderColor = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.55f),
                                selectedBorderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.65f)
                            ),
                            colors = FilterChipDefaults.filterChipColors(
                                containerColor = MaterialTheme.colorScheme.surfaceContainer,
                                selectedContainerColor = MaterialTheme.colorScheme.primaryContainer,
                                selectedLabelColor = MaterialTheme.colorScheme.onPrimaryContainer,
                                selectedLeadingIconColor = MaterialTheme.colorScheme.primary
                            )
                        )
                    }
                }
                if (personFilter != PersonFilter.WOMEN_AND_MEN) {
                    Row(
                        verticalAlignment = Alignment.Top,
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        modifier = Modifier.padding(top = 2.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Info,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.tertiary,
                            modifier = Modifier
                                .padding(top = 2.dp)
                                .size(14.dp)
                        )
                        Text(
                            text = stringResource(R.string.gender_accuracy_disclaimer),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                }
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f))

            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(
                    text = "نمط التمويه",
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                WrappingFlowRow(
                    horizontalSpacing = 8.dp,
                    verticalSpacing = 8.dp
                ) {
                    BlurStyle.primaryStyles.forEach { style ->
                        val icon = when (style) {
                            BlurStyle.GAUSSIAN -> Icons.Rounded.BlurOn
                            BlurStyle.PIXELATE -> Icons.Rounded.GridView
                            BlurStyle.SOLID_BLACK -> Icons.Rounded.VisibilityOff
                            BlurStyle.SOLID_GRAY -> Icons.Rounded.Shield
                            BlurStyle.FROSTED_SOLID -> Icons.Rounded.Shield
                        }
                        val selected = blurStyle == style ||
                            (blurStyle == BlurStyle.FROSTED_SOLID && style == BlurStyle.SOLID_GRAY)
                        FilterChip(
                            selected = selected,
                            onClick = { onBlurStyleChange(style) },
                            modifier = Modifier
                                .minimumInteractiveComponentSize()
                                .testTag("blur_style_${style.name.lowercase()}"),
                            label = { Text(style.titleAr) },
                            leadingIcon = {
                                Icon(
                                    imageVector = icon,
                                    contentDescription = null,
                                    modifier = Modifier.size(18.dp)
                                )
                            },
                            border = FilterChipDefaults.filterChipBorder(
                                enabled = true,
                                selected = selected,
                                borderColor = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.55f),
                                selectedBorderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.65f)
                            ),
                            colors = FilterChipDefaults.filterChipColors(
                                containerColor = MaterialTheme.colorScheme.surfaceContainer,
                                selectedContainerColor = MaterialTheme.colorScheme.primaryContainer,
                                selectedLabelColor = MaterialTheme.colorScheme.onPrimaryContainer,
                                selectedLeadingIconColor = MaterialTheme.colorScheme.primary
                            )
                        )
                    }
                }
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f))

            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(
                    text = "نطاق التمويه (بدون مربعات)",
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                WrappingFlowRow(
                    horizontalSpacing = 8.dp,
                    verticalSpacing = 8.dp
                ) {
                    BlurTarget.entries.forEach { target ->
                        val icon = when (target) {
                            BlurTarget.EYES_ONLY -> Icons.Rounded.RemoveRedEye
                            BlurTarget.FULL_FACE -> Icons.Rounded.Face
                            BlurTarget.PERSONS_AND_FACES -> Icons.Rounded.Groups
                            BlurTarget.FULL_PERSON -> Icons.Rounded.Person
                        }
                        val selected = blurTarget == target
                        FilterChip(
                            selected = selected,
                            onClick = { onBlurTargetChange(target) },
                            modifier = Modifier
                                .minimumInteractiveComponentSize()
                                .testTag("blur_target_${target.name.lowercase()}"),
                            label = { Text(target.titleAr) },
                            leadingIcon = {
                                Icon(
                                    imageVector = icon,
                                    contentDescription = null,
                                    modifier = Modifier.size(18.dp)
                                )
                            },
                            border = FilterChipDefaults.filterChipBorder(
                                enabled = true,
                                selected = selected,
                                borderColor = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.55f),
                                selectedBorderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.65f)
                            ),
                            colors = FilterChipDefaults.filterChipColors(
                                containerColor = MaterialTheme.colorScheme.surfaceContainer,
                                selectedContainerColor = MaterialTheme.colorScheme.secondaryContainer,
                                selectedLabelColor = MaterialTheme.colorScheme.onSecondaryContainer,
                                selectedLeadingIconColor = MaterialTheme.colorScheme.primary
                            )
                        )
                    }
                }
            }

            if (showImageLimbOptions) {
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f))

                Column(
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                    modifier = Modifier.testTag("image_limb_blur_section")
                ) {
                    Text(
                        text = "تمويه الأطراف (وسيط الصور)",
                        style = MaterialTheme.typography.labelLarge,
                        fontWeight = FontWeight.Bold,
                        color = MaterialTheme.colorScheme.onSurface
                    )

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(
                            modifier = Modifier
                                .weight(1f)
                                .padding(end = 8.dp)
                        ) {
                            Text(
                                text = "تمويه اليدين والذراعين",
                                style = MaterialTheme.typography.labelLarge,
                                fontWeight = FontWeight.SemiBold,
                                color = MaterialTheme.colorScheme.onSurface
                            )
                            Text(
                                text = "يموّه اليدين والذراعين التابعتين للفئة المختارة فقط",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        Switch(
                            checked = blurImageHands,
                            onCheckedChange = onBlurImageHandsChange,
                            modifier = Modifier
                                .minimumInteractiveComponentSize()
                                .testTag("image_blur_hands_switch")
                        )
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(
                            modifier = Modifier
                                .weight(1f)
                                .padding(end = 8.dp)
                        ) {
                            Text(
                                text = "تمويه الرجلين والساقين",
                                style = MaterialTheme.typography.labelLarge,
                                fontWeight = FontWeight.SemiBold,
                                color = MaterialTheme.colorScheme.onSurface
                            )
                            Text(
                                text = "يموّه الرجلين والساقين والقدمين التابعتين للفئة المختارة فقط",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        Switch(
                            checked = blurImageLegs,
                            onCheckedChange = onBlurImageLegsChange,
                            modifier = Modifier
                                .minimumInteractiveComponentSize()
                                .testTag("image_blur_legs_switch")
                        )
                    }
                }
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f))

            val strengthLevel = AppSettings.intensityToLevel(blurIntensity)
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "قوة التمويه (1 - 10)",
                        style = MaterialTheme.typography.labelLarge,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    Surface(
                        shape = RoundedCornerShape(50),
                        color = MaterialTheme.colorScheme.primaryContainer
                    ) {
                        Text(
                            text = "$strengthLevel / 10",
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                            fontWeight = FontWeight.Bold,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 3.dp)
                        )
                    }
                }
                Slider(
                    value = strengthLevel.toFloat(),
                    onValueChange = { rawLevel ->
                        onBlurIntensityChange(AppSettings.levelToIntensity(rawLevel.roundToInt()))
                    },
                    valueRange = 1f..10f,
                    steps = 8,
                    modifier = Modifier
                        .fillMaxWidth()
                        .testTag("blur_intensity_slider"),
                    colors = SliderDefaults.colors(
                        thumbColor = MaterialTheme.colorScheme.primary,
                        activeTrackColor = MaterialTheme.colorScheme.primary,
                        inactiveTrackColor = MaterialTheme.colorScheme.surfaceContainerHigh
                    )
                )

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Row(
                        modifier = Modifier.weight(1f),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.AutoFixHigh,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.size(18.dp)
                        )
                        Column {
                            Text(
                                text = "تحديد قوة الضباب تلقائياً (AI)",
                                style = MaterialTheme.typography.labelLarge,
                                fontWeight = FontWeight.SemiBold,
                                color = MaterialTheme.colorScheme.onSurface
                            )
                            Text(
                                text = if (aiAutoBlurStrength) {
                                    "يضبط القوة تلقائياً حسب حجم الوجه وتفاصيل المشهد"
                                } else {
                                    "مُخصّص يدوياً ($strengthLevel / 10) • فعّله للعودة للتلقائي"
                                },
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                    }
                    Switch(
                        checked = aiAutoBlurStrength,
                        onCheckedChange = onAiAutoBlurStrengthChange,
                        modifier = Modifier
                            .minimumInteractiveComponentSize()
                            .testTag("ai_auto_blur_strength_switch")
                    )
                }

                HorizontalDivider(
                    color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.35f),
                    modifier = Modifier.padding(vertical = 4.dp)
                )

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Row(
                        modifier = Modifier.weight(1f),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.DarkMode,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.size(18.dp)
                        )
                        Column {
                            Text(
                                text = "تدرج رمادي (أبيض وأسود)",
                                style = MaterialTheme.typography.labelLarge,
                                fontWeight = FontWeight.SemiBold,
                                color = MaterialTheme.colorScheme.onSurface
                            )
                            Text(
                                text = "يزيل الألوان داخل منطقة التمويه والبيكسلات",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                    }
                    Switch(
                        checked = grayscaleBlur,
                        onCheckedChange = onGrayscaleBlurChange,
                        modifier = Modifier.testTag("grayscale_blur_switch")
                    )
                }
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f))

            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Icon(
                        imageVector = Icons.Rounded.AutoFixHigh,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.size(18.dp)
                    )
                    Text(
                        text = "دقة وملاحظة الذكاء الاصطناعي",
                        style = MaterialTheme.typography.labelLarge,
                        fontWeight = FontWeight.Bold,
                        color = MaterialTheme.colorScheme.onSurface
                    )
                }

                WrappingFlowRow(
                    horizontalSpacing = 8.dp,
                    verticalSpacing = 8.dp
                ) {
                    AiObservationLevel.entries.forEach { level ->
                        val selected = aiObservationLevel == level
                        FilterChip(
                            selected = selected,
                            onClick = { onAiObservationLevelChange(level) },
                            modifier = Modifier
                                .minimumInteractiveComponentSize()
                                .testTag("ai_observation_${level.name.lowercase()}"),
                            label = { Text(level.titleAr) },
                            border = FilterChipDefaults.filterChipBorder(
                                enabled = true,
                                selected = selected,
                                borderColor = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.55f),
                                selectedBorderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.65f)
                            ),
                            colors = FilterChipDefaults.filterChipColors(
                                containerColor = MaterialTheme.colorScheme.surfaceContainer,
                                selectedContainerColor = MaterialTheme.colorScheme.primaryContainer,
                                selectedLabelColor = MaterialTheme.colorScheme.onPrimaryContainer
                            )
                        )
                    }
                }

                Text(
                    text = aiObservationLevel.subtitleAr,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )

                val clampedConfidence = confidenceThreshold.coerceIn(
                    AppSettings.MIN_CONFIDENCE_THRESHOLD,
                    AppSettings.MAX_CONFIDENCE_THRESHOLD
                )
                val confidencePct = (clampedConfidence * 100f).roundToInt()

                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = "عتبة الثقة",
                            style = MaterialTheme.typography.labelLarge,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Surface(
                            shape = RoundedCornerShape(50),
                            color = MaterialTheme.colorScheme.primaryContainer
                        ) {
                            Text(
                                text = "$confidencePct%",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onPrimaryContainer,
                                fontWeight = FontWeight.Bold,
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 3.dp)
                            )
                        }
                    }
                    Slider(
                        value = clampedConfidence,
                        onValueChange = { rawValue ->
                            val snapped = ((rawValue * 20f).roundToInt() / 20f).coerceIn(
                                AppSettings.MIN_CONFIDENCE_THRESHOLD,
                                AppSettings.MAX_CONFIDENCE_THRESHOLD
                            )
                            onConfidenceThresholdChange(snapped)
                        },
                        valueRange = AppSettings.MIN_CONFIDENCE_THRESHOLD..AppSettings.MAX_CONFIDENCE_THRESHOLD,
                        steps = 6,
                        modifier = Modifier
                            .fillMaxWidth()
                            .testTag("confidence_threshold_slider"),
                        colors = SliderDefaults.colors(
                            thumbColor = MaterialTheme.colorScheme.primary,
                            activeTrackColor = MaterialTheme.colorScheme.primary,
                            inactiveTrackColor = MaterialTheme.colorScheme.surfaceContainerHigh
                        )
                    )
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(
                        modifier = Modifier
                            .weight(1f)
                            .padding(end = 8.dp)
                    ) {
                        Text(
                            text = "إلغاء فوري عند غياب الهدف",
                            style = MaterialTheme.typography.labelLarge,
                            fontWeight = FontWeight.SemiBold,
                            color = MaterialTheme.colorScheme.onSurface
                        )
                        Text(
                            text = "يزيل التمويه فوراً عند اختفاء العنصر أو تغيير المشهد",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    Switch(
                        checked = immediateClearOnAbsence,
                        onCheckedChange = onImmediateClearOnAbsenceChange,
                        modifier = Modifier.testTag("immediate_clear_switch")
                    )
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(
                        modifier = Modifier
                            .weight(1f)
                            .padding(end = 8.dp)
                    ) {
                        Text(
                            text = "مؤشر تتبع الهدف المقفول (اختياري)",
                            style = MaterialTheme.typography.labelLarge,
                            fontWeight = FontWeight.SemiBold,
                            color = MaterialTheme.colorScheme.onSurface
                        )
                        Text(
                            text = "مخفي افتراضياً لتمويه نظيف • يظهر إطاراً رفيعاً على الهدف المطابق فقط",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    Switch(
                        checked = showTrackingIndicator,
                        onCheckedChange = onShowTrackingIndicatorChange,
                        modifier = Modifier.testTag("tracking_indicator_switch")
                    )
                }
            }
        }
    }
}

@Composable
fun SectionHeader(
    title: String,
    subtitle: String? = null,
    modifier: Modifier = Modifier
) {
    Row(
        modifier = modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Box(
            modifier = Modifier
                .width(4.dp)
                .height(22.dp)
                .clip(RoundedCornerShape(50))
                .background(MaterialTheme.colorScheme.primary)
        )
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = title,
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.Bold,
                color = MaterialTheme.colorScheme.onBackground
            )
            if (!subtitle.isNullOrBlank()) {
                Spacer(modifier = Modifier.height(2.dp))
                Text(
                    text = subtitle,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        }
    }
}

@Composable
fun InfoBannerCard(
    title: String,
    body: String,
    icon: ImageVector,
    isWarning: Boolean = false,
    modifier: Modifier = Modifier
) {
    val containerColor = if (isWarning) {
        MaterialTheme.colorScheme.tertiaryContainer.copy(alpha = 0.52f)
    } else {
        MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.42f)
    }
    val contentColor = if (isWarning) {
        MaterialTheme.colorScheme.onTertiaryContainer
    } else {
        MaterialTheme.colorScheme.onPrimaryContainer
    }
    val borderColor = if (isWarning) {
        MaterialTheme.colorScheme.tertiary.copy(alpha = 0.35f)
    } else {
        MaterialTheme.colorScheme.primary.copy(alpha = 0.30f)
    }

    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(20.dp),
        color = containerColor,
        contentColor = contentColor,
        border = BorderStroke(1.dp, borderColor)
    ) {
        Row(
            modifier = Modifier.padding(16.dp),
            verticalAlignment = Alignment.Top
        ) {
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = if (isWarning) MaterialTheme.colorScheme.tertiary else MaterialTheme.colorScheme.primary,
                modifier = Modifier
                    .padding(top = 2.dp)
                    .size(20.dp)
            )
            Spacer(modifier = Modifier.width(12.dp))
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(
                    text = title,
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold
                )
                Text(
                    text = body,
                    style = MaterialTheme.typography.bodySmall
                )
            }
        }
    }
}
