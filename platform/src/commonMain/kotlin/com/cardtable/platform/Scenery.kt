package com.cardtable.platform

import androidx.compose.ui.layout.positionInWindow
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.material3.HorizontalDivider
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.zIndex
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.LinearEasing
import androidx.compose.foundation.Canvas
import androidx.compose.ui.unit.DpOffset
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.key
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.tween
import androidx.compose.animation.core.Animatable
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.wrapContentSize
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.Density
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import kotlin.math.cos
import kotlin.math.roundToInt

/**
 * The café theme's table props, drawn (no stock art): the player's own pint
 * and a cup of tea float above the desert, their shadows on the sand; a music
 * box plays on the sand below the bare tree. Each change of [cheers] (a
 * trick made of a 7, 8, 9 and 10) raises the pint for a toast.
 */
@Composable
fun androidx.compose.foundation.layout.BoxScope.TableDecor(cheers: Int) {
    val anim = rememberInfiniteTransition(label = "decor")
    val time by anim.animateFloat(0f, 1f, infiniteRepeatable(tween(4000, easing = LinearEasing)), label = "time")
    // the toast: lift, clink, set down. The count seen at first composition
    // does not play, so coming back to the table does not toast again.
    val schol = remember { Animatable(0f) }
    var toasted by remember { mutableStateOf(cheers) }
    LaunchedEffect(cheers) {
        if (cheers == toasted) return@LaunchedEffect
        toasted = cheers
        schol.snapTo(0f); schol.animateTo(1f, tween(1300, easing = LinearEasing)); schol.snapTo(0f)
    }
    val p = schol.value
    fun ease(x: Float) = x.coerceIn(0f, 1f).let { it * it * (3 - 2 * it) }
    val up = when { p <= 0f -> 0f; p < .25f -> ease(p / .25f); p < .7f -> 1f; else -> ease((1f - p) / .3f) }
    // the clink: a quick forward jolt once the glass is up
    val clink = if (p in .25f..0.7f) kotlin.math.sin((p - .25f) / .45f * 2 * kotlin.math.PI.toFloat() * 1.5f) * (1f - (p - .25f) / .45f) else 0f
    // the player's pint, at their own corner of the table, on a coaster
    Box(Modifier.align(Alignment.BottomStart).offset(x = 8.dp, y = (-6).dp).size(58.dp, 72.dp)) {
        Canvas(Modifier.matchParentSize()) {
            drawOval(Color(0x55180C04).copy(alpha = .33f * (1f - .7f * up)), Offset(size.width * .06f, size.height * .80f), androidx.compose.ui.geometry.Size(size.width * .92f, size.height * .2f))
            drawOval(Brush.radialGradient(listOf(Color(0xFFD9C3A0), Color(0xFFB89A70))), Offset(size.width * .04f, size.height * .76f),
                androidx.compose.ui.geometry.Size(size.width * .92f, size.height * .2f))
        }
        Canvas(Modifier.align(Alignment.TopCenter).size(38.dp, 62.dp).graphicsLayer {
            // raised toward the table centre, pivoting on the glass's foot
            transformOrigin = TransformOrigin(.5f, 1f)
            translationY = -22.dp.toPx() * up
            translationX = 6.dp.toPx() * up + 3.dp.toPx() * clink
            rotationZ = 14f * up + 6f * clink
            scaleX = 1f + .14f * up; scaleY = scaleX
        }) { drawBeer(time, splash = if (p in .25f..0.75f) (p - .25f) / .5f else 0f) }
        if (p > 0f) {
            val a = ease((p - .22f) / .1f) * ease((.95f - p) / .15f)
            Text(tl("Cheers!", "Schol!", "Наздраве!"), color = Gold, fontSize = 15.sp, fontWeight = FontWeight.Black,
                modifier = Modifier.align(Alignment.TopStart).offset(x = 38.dp, y = (-58).dp)
                    .wrapContentSize(unbounded = true)
                    .graphicsLayer { alpha = a; scaleX = .7f + .3f * a; scaleY = scaleX; rotationZ = -8f })
        }
    }
    Box(Modifier.align(Alignment.TopEnd).offset(x = (-8).dp, y = 14.dp).size(64.dp, 56.dp)) {
        Canvas(Modifier.matchParentSize()) {
            drawOval(Color(0x55180C04), Offset(size.width * .02f, size.height * .82f), androidx.compose.ui.geometry.Size(size.width * .98f, size.height * .18f))
        }
        Canvas(Modifier.matchParentSize()) { drawTea(time) }
    }
    Canvas(Modifier.align(Alignment.TopStart).offset(x = 10.dp, y = 8.dp).size(60.dp, 66.dp)) { drawMusicBox(time) }
    Canvas(Modifier.align(Alignment.BottomEnd).offset(x = (-8).dp, y = (-6).dp).size(104.dp, 66.dp)) { drawClockOnBook() }
    // the elephant crosses slowly below the tea
    val walk by anim.animateFloat(0f, 1f, infiniteRepeatable(tween(26000, easing = LinearEasing), RepeatMode.Reverse), label = "walk")
    Canvas(Modifier.align(Alignment.TopEnd).offset(x = (-14 - 30 * walk).dp, y = 78.dp).size(42.dp, 58.dp)
        .graphicsLayer { scaleX = if (walk > .5f) 1f else -1f }) { drawStiltElephant(time * 4f % 1f) }
}

/** [splash] runs 0..1 over a toast: foam drops jump off the rim (0 = none). */
fun androidx.compose.ui.graphics.drawscope.DrawScope.drawBeer(time: Float, splash: Float = 0f) {
    val w = size.width; val h = size.height
    val topY = h * .04f; val botY = h * .97f; val inset = w * .11f
    fun xl(y: Float) = inset * (y - topY) / (botY - topY)
    val glass = androidx.compose.ui.graphics.Path().apply {
        moveTo(0f, topY); lineTo(w, topY); lineTo(w - inset, botY); lineTo(inset, botY); close()
    }
    // beer body
    val beerTop = h * .25f
    val beer = androidx.compose.ui.graphics.Path().apply {
        moveTo(xl(beerTop) + 1.5f, beerTop); lineTo(w - xl(beerTop) - 1.5f, beerTop); lineTo(w - inset - 1.5f, botY - h * .07f); lineTo(inset + 1.5f, botY - h * .07f); close()
    }
    drawPath(beer, Brush.verticalGradient(listOf(Color(0xFFF6C35A), Color(0xFFE09A22), Color(0xFFB06A10)), startY = beerTop, endY = botY))
    drawPath(beer, Brush.horizontalGradient(listOf(Color(0x66401E00), Color.Transparent, Color(0x33FFF3C0), Color.Transparent, Color(0x77401E00))))
    // rising bubbles
    for (k in 0 until 9) {
        val bx = w * (.25f + .5f * ((k * 37) % 9) / 9f)
        val phase = (time + k / 9f) % 1f
        val by = botY - h * .1f - phase * (botY - beerTop - h * .12f)
        drawCircle(Color.White.copy(alpha = .55f * (1 - phase) + .15f), 0.9f + (k % 3) * .4f, Offset(bx, by))
    }
    // foam head: a band with a bubbly top edge
    val foamTop = h * .10f
    drawRect(Brush.verticalGradient(listOf(Color(0xFFFFFCF2), Color(0xFFF1E3C4)), startY = foamTop, endY = beerTop + 2f),
        Offset(xl(foamTop) + 1f, foamTop), androidx.compose.ui.geometry.Size(w - 2 * xl(foamTop) - 2f, beerTop - foamTop + 2f))
    for (k in 0..5) drawCircle(Color(0xFFFFFDF6), w * .1f, Offset(w * (.1f + .16f * k), foamTop + h * .005f))
    drawCircle(Color(0xFFFFFDF6), w * .12f, Offset(w * .78f, foamTop - h * .035f))
    // glass: thick base, rim, highlights, condensation
    drawRect(Color(0x55DDEEFF), Offset(inset, botY - h * .07f), androidx.compose.ui.geometry.Size(w - 2 * inset, h * .07f))
    drawPath(glass, Color.White.copy(alpha = .55f), style = androidx.compose.ui.graphics.drawscope.Stroke(1.4f))
    drawLine(Color.White.copy(alpha = .55f), Offset(w * .2f, h * .3f), Offset(w * .24f, h * .86f), strokeWidth = w * .06f)
    drawLine(Color.White.copy(alpha = .25f), Offset(w * .78f, h * .32f), Offset(w * .74f, h * .8f), strokeWidth = w * .03f)
    for (k in 0 until 7) drawCircle(Color.White.copy(alpha = .45f), 1.1f, Offset(w * (.3f + .07f * ((k * 5) % 7)), h * (.4f + .07f * k)))
    if (splash > 0f) for (k in 0 until 6) {
        // each drop flies up and out, then falls back, fading
        val vx = (k - 2.5f) * .09f + .12f
        val x = w * (.5f + vx * splash * 2.2f)
        val y = topY - h * (.42f * splash - .5f * splash * splash) * (1f + .25f * (k % 3))
        drawCircle(Color(0xFFFFFDF6).copy(alpha = (1f - splash) * .95f), w * (.045f + .015f * (k % 2)), Offset(x, y))
    }
}

fun androidx.compose.ui.graphics.drawscope.DrawScope.drawTea(time: Float) {
    val w = size.width; val h = size.height
    val sz = { a: Float, b: Float -> androidx.compose.ui.geometry.Size(a, b) }
    // saucer
    drawOval(Brush.verticalGradient(listOf(Color(0xFFFFFFFF), Color(0xFFD8D4CC)), startY = h * .78f, endY = h), Offset(0f, h * .78f), sz(w, h * .2f))
    drawOval(Color(0xFFC9A54E), Offset(0f, h * .78f), sz(w, h * .2f), style = androidx.compose.ui.graphics.drawscope.Stroke(1.2f))
    drawOval(Color(0x22000000), Offset(w * .25f, h * .82f), sz(w * .5f, h * .1f))
    // cup body
    val l = w * .14f; val r = w * .78f; val top = h * .36f; val foot = h * .86f
    val body = androidx.compose.ui.graphics.Path().apply {
        moveTo(l, top)
        cubicTo(l, h * .72f, w * .3f, foot, (l + r) / 2, foot)
        cubicTo(w * .62f, foot, r, h * .72f, r, top)
        close()
    }
    drawPath(body, Brush.horizontalGradient(listOf(Color(0xFFCFCBC2), Color(0xFFFFFFFF), Color(0xFFF4F1EA), Color(0xFFBDB8AE)), startX = l, endX = r))
    drawLine(Color(0xFFC9A54E), Offset(l + w * .03f, h * .5f), Offset(r - w * .03f, h * .5f), strokeWidth = 1.2f)
    // handle
    drawArc(Color(0xFFE6E2DA), -70f, 160f, false, Offset(r - w * .1f, h * .42f), sz(w * .22f, h * .26f),
        style = androidx.compose.ui.graphics.drawscope.Stroke(w * .05f))
    // tea surface and gilded rim
    drawOval(Brush.radialGradient(listOf(Color(0xFFC07A30), Color(0xFF8A4A14)), center = Offset((l + r) / 2, top), radius = (r - l) / 2),
        Offset(l + 1.5f, top - h * .06f), sz(r - l - 3f, h * .12f))
    drawOval(Color(0xFFD4AF5A), Offset(l, top - h * .065f), sz(r - l, h * .13f), style = androidx.compose.ui.graphics.drawscope.Stroke(1.6f))
    drawOval(Color.White.copy(alpha = .35f), Offset(l + w * .1f, top - h * .03f), sz(w * .16f, h * .03f))
    // steam
    for (k in 0..2) {
        val phase = (time + k / 3f) % 1f
        val x0 = w * (.32f + .14f * k); val y0 = top - h * .08f
        val path = androidx.compose.ui.graphics.Path()
        for (i in 0..12) {
            val f = i / 12f
            val x = x0 + w * .05f * kotlin.math.sin((f * 6 + phase * 6.28f + k).toDouble()).toFloat()
            val y = y0 - f * h * .34f - phase * h * .05f
            if (i == 0) path.moveTo(x, y) else path.lineTo(x, y)
        }
        drawPath(path, Color.White.copy(alpha = .35f * (1 - phase) + .05f), style = androidx.compose.ui.graphics.drawscope.Stroke(2.2f, cap = androidx.compose.ui.graphics.StrokeCap.Round))
    }
}

fun androidx.compose.ui.graphics.drawscope.DrawScope.drawMusicBox(time: Float) {
    val w = size.width; val h = size.height
    val sz = { a: Float, b: Float -> androidx.compose.ui.geometry.Size(a, b) }
    val bx = w * .08f; val by = h * .55f; val bw = w * .78f; val bh = h * .34f
    // shadow on the sand
    drawOval(Color(0x442A1E14), Offset(bx - w * .02f, by + bh - h * .03f), sz(bw * 1.2f, h * .1f))
    // open lid, tilted back, with its mirror
    val lid = androidx.compose.ui.graphics.Path().apply {
        moveTo(bx, by); lineTo(bx + w * .06f, by - h * .38f); lineTo(bx + bw + w * .06f, by - h * .38f); lineTo(bx + bw, by); close()
    }
    drawPath(lid, Brush.verticalGradient(listOf(Color(0xFF6E431F), Color(0xFF4A2A12)), startY = by - h * .38f, endY = by))
    val mirror = androidx.compose.ui.graphics.Path().apply {
        moveTo(bx + w * .06f, by - h * .03f); lineTo(bx + w * .1f, by - h * .33f); lineTo(bx + bw - w * .0f, by - h * .33f); lineTo(bx + bw - w * .05f, by - h * .03f); close()
    }
    drawPath(mirror, Brush.linearGradient(listOf(Color(0xFFDCE6F0), Color(0xFF8FA3BA), Color(0xFFE8EEF4))))
    // the box
    drawRoundRect(Brush.verticalGradient(listOf(Color(0xFF9A6434), Color(0xFF5E3A1A)), startY = by, endY = by + bh),
        Offset(bx, by), sz(bw, bh), cornerRadius = androidx.compose.ui.geometry.CornerRadius(3f, 3f))
    drawRect(Color(0xFFD4AF5A), Offset(bx, by + bh * .12f), sz(bw, 1.6f))
    drawRect(Color(0xFFD4AF5A), Offset(bx, by + bh * .82f), sz(bw, 1.6f))
    drawCircle(Color(0xFF2A1A0C), 1.8f, Offset(bx + bw / 2, by + bh * .45f))
    drawLine(Color(0xFF2A1A0C), Offset(bx + bw / 2, by + bh * .45f), Offset(bx + bw / 2, by + bh * .6f), strokeWidth = 1.4f)
    // winding key
    drawLine(Color(0xFFD4AF5A), Offset(bx + bw, by + bh * .5f), Offset(bx + bw + w * .08f, by + bh * .5f), strokeWidth = 2f)
    drawOval(Color(0xFFD4AF5A), Offset(bx + bw + w * .06f, by + bh * .3f), sz(w * .06f, bh * .4f))
    // the dancer, turning (a squeezed width fakes the spin)
    val cx = bx + bw / 2; val spin = kotlin.math.cos(time * 6.283f * 2).toFloat()
    val sw = (.35f + .65f * kotlin.math.abs(spin))
    drawLine(Color(0xFFF2E6D6), Offset(cx, by - h * .02f), Offset(cx, by - h * .14f), strokeWidth = 1.6f)
    val tutu = androidx.compose.ui.graphics.Path().apply {
        moveTo(cx - w * .12f * sw, by - h * .14f); lineTo(cx + w * .12f * sw, by - h * .14f); lineTo(cx, by - h * .22f); close()
    }
    drawPath(tutu, Color(0xFFF4C6CF))
    drawLine(Color(0xFFF2E6D6), Offset(cx, by - h * .2f), Offset(cx, by - h * .28f), strokeWidth = 1.6f)
    drawLine(Color(0xFFF2E6D6), Offset(cx - w * .07f * sw, by - h * .31f), Offset(cx + w * .07f * sw, by - h * .31f), strokeWidth = 1.2f)
    drawCircle(Color(0xFFF2E6D6), w * .035f, Offset(cx, by - h * .31f))
    // a few notes drifting up
    for (k in 0..1) {
        val phase = (time + k * .5f) % 1f
        val nx = bx + bw * (.75f + .2f * k) + w * .08f * kotlin.math.sin(phase * 6.283f).toFloat()
        val ny = by - h * .1f - phase * h * .45f
        val a = (1 - phase) * .9f
        drawCircle(Color(0xFF2A1A0C).copy(alpha = a), 2.4f, Offset(nx, ny))
        drawLine(Color(0xFF2A1A0C).copy(alpha = a), Offset(nx + 2.2f, ny), Offset(nx + 2.2f, ny - h * .1f), strokeWidth = 1.2f)
    }
}

/**
 * Bulgarian Mehana (tavern) table props, drawn on Canvas:
 * - Bottom-left: faceted aged rakija glass on an embroidered shevitsa coaster (raises with "Наздраве!" on cheers)
 * - Top-right: Trojan glazed ceramic pitcher (троянска стомна) paired with a glass of ruby red wine (червено вино)
 * - Top-left: fresh Shopska salad (шопска салата) in a Trojan clay bowl
 * - Bottom-right: steaming Trojan clay gyuveche (гювече) with baked egg, sirene, peppers and tilted lid
 */
@Composable
fun androidx.compose.foundation.layout.BoxScope.MehanaDecor(cheers: Int = 0) {
    val anim = rememberInfiniteTransition(label = "mehana")
    val time by anim.animateFloat(0f, 1f, infiniteRepeatable(tween(4200, easing = LinearEasing)), label = "steam")
    val nazdrave = remember { Animatable(0f) }
    var toasted by remember { mutableStateOf(cheers) }
    LaunchedEffect(cheers) {
        if (cheers == toasted) return@LaunchedEffect
        toasted = cheers
        nazdrave.snapTo(0f); nazdrave.animateTo(1f, tween(1300, easing = LinearEasing)); nazdrave.snapTo(0f)
    }
    val p = nazdrave.value
    fun ease(x: Float) = x.coerceIn(0f, 1f).let { it * it * (3 - 2 * it) }
    val up = when { p <= 0f -> 0f; p < .25f -> ease(p / .25f); p < .7f -> 1f; else -> ease((1f - p) / .3f) }
    val clink = if (p in .25f..0.7f) kotlin.math.sin((p - .25f) / .45f * 2 * kotlin.math.PI.toFloat() * 1.5f) * (1f - (p - .25f) / .45f) else 0f

    // Bottom-left: rakija glass on a woven red-and-cream shevitsa coaster
    Box(Modifier.align(Alignment.BottomStart).offset(x = 12.dp, y = (-10).dp).size(56.dp, 68.dp)) {
        Canvas(Modifier.matchParentSize()) {
            val sz = { a: Float, b: Float -> androidx.compose.ui.geometry.Size(a, b) }
            drawOval(Color(0x66120804).copy(alpha = .42f * (1f - .65f * up)), Offset(size.width * .06f, size.height * .77f), sz(size.width * .88f, size.height * .20f))
            drawOval(Color(0xFFF3E4C8), Offset(size.width * .05f, size.height * .73f), sz(size.width * .90f, size.height * .20f))
            drawOval(Color(0xFF9C1F24), Offset(size.width * .11f, size.height * .752f), sz(size.width * .78f, size.height * .156f),
                style = androidx.compose.ui.graphics.drawscope.Stroke(2.2f))
            drawOval(Color(0xFF286238), Offset(size.width * .18f, size.height * .775f), sz(size.width * .64f, size.height * .11f),
                style = androidx.compose.ui.graphics.drawscope.Stroke(1.2f))
        }
        Canvas(Modifier.align(Alignment.TopCenter).size(34.dp, 54.dp).graphicsLayer {
            transformOrigin = TransformOrigin(.5f, 1f)
            translationY = -20.dp.toPx() * up
            translationX = 6.dp.toPx() * up + 3.dp.toPx() * clink
            rotationZ = 14f * up + 6f * clink
            scaleX = 1f + .14f * up; scaleY = scaleX
        }) { drawRakijaGlass() }
        if (p > 0f) {
            val a = ease((p - .22f) / .1f) * ease((.95f - p) / .15f)
            Text(tl("Cheers!", "Schol!", "Наздраве!"), color = GoldBright, fontSize = 15.sp, fontWeight = FontWeight.Black,
                modifier = Modifier.align(Alignment.TopStart).offset(x = 34.dp, y = (-48).dp)
                    .wrapContentSize(unbounded = true)
                    .graphicsLayer { alpha = a; scaleX = .7f + .3f * a; scaleY = scaleX; rotationZ = -8f })
        }
    }

    // Top-right: Trojan painted pottery pitcher + ruby red wine glass
    Canvas(Modifier.align(Alignment.TopEnd).offset(x = (-12).dp, y = 10.dp).size(76.dp, 64.dp)) {
        drawTrojanWineSet()
    }

    // Top-left: fresh Shopska salad in a Trojan glazed clay bowl
    Canvas(Modifier.align(Alignment.TopStart).offset(x = 12.dp, y = 10.dp).size(66.dp, 54.dp)) {
        drawShopskaSalad()
    }

    // Bottom-right: steaming Trojan clay gyuveche pot with tilted lid
    Canvas(Modifier.align(Alignment.BottomEnd).offset(x = (-12).dp, y = (-10).dp).size(74.dp, 60.dp)) {
        drawGyuveche(time)
    }
}

fun androidx.compose.ui.graphics.drawscope.DrawScope.drawRakijaGlass() {
    val w = size.width; val h = size.height
    val sz = { a: Float, b: Float -> androidx.compose.ui.geometry.Size(a, b) }
    val topY = h * .10f; val botY = h * .96f; val inset = w * .17f
    fun xl(y: Float) = inset * (y - topY) / (botY - topY)
    // subtle glass backdrop
    val glass = androidx.compose.ui.graphics.Path().apply {
        moveTo(0f, topY); lineTo(w, topY); lineTo(w - inset, botY); lineTo(inset, botY); close()
    }
    drawPath(glass, Color(0x22FFF8E8))
    // golden aged grape rakija (отлежала ракия)
    val liqTop = h * .34f; val baseTop = botY - h * .17f
    val liq = androidx.compose.ui.graphics.Path().apply {
        moveTo(xl(liqTop) + 1.5f, liqTop); lineTo(w - xl(liqTop) - 1.5f, liqTop)
        lineTo(w - inset - 1.5f, baseTop); lineTo(inset + 1.5f, baseTop); close()
    }
    drawPath(liq, Brush.verticalGradient(listOf(Color(0xFFF9D978), Color(0xFFE09E2A), Color(0xFFA86210)), startY = liqTop, endY = baseTop))
    drawPath(liq, Brush.horizontalGradient(listOf(Color(0x44401B00), Color.Transparent, Color(0x44FFF4C4), Color.Transparent, Color(0x55401B00))))
    // meniscus & tiny ice cube shimmer
    drawOval(Color(0xAAFFF7DC), Offset(xl(liqTop) + 2f, liqTop - h * .032f), sz(w - 2 * xl(liqTop) - 4f, h * .064f))
    drawRoundRect(Color(0x55FFFFFF), Offset(w * .44f, liqTop + h * .06f), sz(w * .22f, h * .14f), cornerRadius = androidx.compose.ui.geometry.CornerRadius(2.5f, 2.5f))
    // heavy faceted crystal base + glass rim + vertical flute highlights
    drawRect(Brush.horizontalGradient(listOf(Color(0x55FFFFFF), Color(0x99FFF8EE), Color(0x44D6E4F0)), startX = inset, endX = w - inset),
        Offset(inset, baseTop), sz(w - 2 * inset, botY - baseTop))
    drawOval(Color.White.copy(alpha = .55f), Offset(0f, topY - h * .03f), sz(w, h * .06f), style = androidx.compose.ui.graphics.drawscope.Stroke(1.3f))
    drawPath(glass, Color.White.copy(alpha = .62f), style = androidx.compose.ui.graphics.drawscope.Stroke(1.4f))
    drawLine(Color.White.copy(alpha = .60f), Offset(w * .20f, h * .18f), Offset(w * .27f, h * .82f), strokeWidth = w * .075f)
    drawLine(Color.White.copy(alpha = .28f), Offset(w * .78f, h * .22f), Offset(w * .72f, h * .78f), strokeWidth = w * .04f)
}

/** Trojan glazed clay pitcher paired with a stemmed glass of deep ruby Bulgarian red wine. */
fun androidx.compose.ui.graphics.drawscope.DrawScope.drawTrojanWineSet() {
    val w = size.width; val h = size.height
    val sz = { a: Float, b: Float -> androidx.compose.ui.geometry.Size(a, b) }

    // --- Right-back: Trojan painted ceramic pitcher (троянска стомна) ---
    val px = w * .36f; val pw = w * .62f; val ph = h * .92f
    drawOval(Color(0x55120804), Offset(px + pw * .12f, ph * .85f), sz(pw * .72f, ph * .14f))
    drawArc(Color(0xFF7B3E1D), -60f, 165f, false, Offset(px + pw * .54f, ph * .24f), sz(pw * .36f, ph * .40f),
        style = androidx.compose.ui.graphics.drawscope.Stroke(pw * .09f))
    val cy = ph * .60f
    drawOval(Brush.horizontalGradient(listOf(Color(0xFF6B3116), Color(0xFFA95729), Color(0xFF8C411D), Color(0xFF4F220E)),
        startX = px + pw * .12f, endX = px + pw * .80f), Offset(px + pw * .12f, ph * .34f), sz(pw * .68f, ph * .56f))
    drawRoundRect(Brush.horizontalGradient(listOf(Color(0xFF6B3116), Color(0xFFA95729), Color(0xFF5A2711)),
        startX = px + pw * .30f, endX = px + pw * .62f), Offset(px + pw * .31f, ph * .10f), sz(pw * .30f, ph * .28f),
        cornerRadius = androidx.compose.ui.geometry.CornerRadius(3f, 3f))
    drawOval(Color(0xFFC4733B), Offset(px + pw * .27f, ph * .07f), sz(pw * .38f, ph * .09f))
    drawOval(Color(0xFF2B1208), Offset(px + pw * .32f, ph * .09f), sz(pw * .28f, ph * .05f))
    val bandY = cy - ph * .05f
    drawLine(Color(0xFFF3E6C8), Offset(px + pw * .15f, bandY), Offset(px + pw * .77f, bandY), strokeWidth = 2.2f)
    drawLine(Color(0xFF2E6B3E), Offset(px + pw * .14f, bandY + ph * .07f), Offset(px + pw * .78f, bandY + ph * .07f), strokeWidth = 2.0f)
    drawLine(Color(0xFFE3B14B), Offset(px + pw * .16f, bandY + ph * .14f), Offset(px + pw * .76f, bandY + ph * .14f), strokeWidth = 1.6f)
    for (k in 0..4) {
        val dx = px + pw * (.22f + k * .12f)
        drawLine(Color(0xFFF3E6C8).copy(alpha = .85f), Offset(dx, bandY - ph * .03f), Offset(dx, bandY + ph * .16f), strokeWidth = 1.3f)
    }
    drawOval(Color.White.copy(alpha = .24f), Offset(px + pw * .24f, ph * .42f), sz(pw * .12f, ph * .18f))

    // --- Left-front: stemmed goblet of Bulgarian ruby red wine (червено вино) ---
    val gx = w * .24f; val gw = w * .34f
    val footY = h * .91f; val stemTop = h * .67f; val rimY = h * .28f
    // shadow & glass base
    drawOval(Color(0x55120804), Offset(gx - gw * .44f, footY - h * .02f), sz(gw * .88f, h * .10f))
    drawOval(Brush.horizontalGradient(listOf(Color(0x88CFD8E0), Color(0xCCFFFFFF), Color(0x77B8C4D0)),
        startX = gx - gw * .38f, endX = gx + gw * .38f), Offset(gx - gw * .38f, footY - h * .04f), sz(gw * .76f, h * .08f))
    // stem
    drawLine(Color(0xCCEEF4FA), Offset(gx, stemTop), Offset(gx, footY), strokeWidth = w * .034f)
    drawLine(Color(0x66FFFFFF), Offset(gx - 0.8f, stemTop), Offset(gx - 0.8f, footY), strokeWidth = 1f)
    // bowl glass shell
    val bowl = androidx.compose.ui.graphics.Path().apply {
        moveTo(gx - gw * .46f, rimY)
        cubicTo(gx - gw * .54f, h * .54f, gx - gw * .30f, stemTop, gx, stemTop)
        cubicTo(gx + gw * .30f, stemTop, gx + gw * .54f, h * .54f, gx + gw * .46f, rimY)
        close()
    }
    drawPath(bowl, Color(0x28FFF4F4))
    // deep ruby red wine inside bowl
    val wineY = h * .45f
    val wine = androidx.compose.ui.graphics.Path().apply {
        moveTo(gx - gw * .46f, wineY)
        cubicTo(gx - gw * .47f, h * .57f, gx - gw * .26f, stemTop - 1f, gx, stemTop - 1f)
        cubicTo(gx + gw * .26f, stemTop - 1f, gx + gw * .47f, h * .57f, gx + gw * .46f, wineY)
        close()
    }
    drawPath(wine, Brush.verticalGradient(listOf(Color(0xFF9C1629), Color(0xFF680B18), Color(0xFF3A040C)), startY = wineY, endY = stemTop))
    drawOval(Color(0xFFBD243A), Offset(gx - gw * .45f, wineY - h * .045f), sz(gw * .90f, h * .09f))
    drawOval(Color(0x66FF9AA8), Offset(gx - gw * .34f, wineY - h * .025f), sz(gw * .34f, h * .035f))
    // bowl outline, rim & highlight
    drawPath(bowl, Color.White.copy(alpha = .68f), style = androidx.compose.ui.graphics.drawscope.Stroke(1.3f))
    drawOval(Color.White.copy(alpha = .72f), Offset(gx - gw * .46f, rimY - h * .04f), sz(gw * .92f, h * .08f),
        style = androidx.compose.ui.graphics.drawscope.Stroke(1.3f))
    drawLine(Color.White.copy(alpha = .58f), Offset(gx - gw * .30f, h * .34f), Offset(gx - gw * .22f, h * .58f), strokeWidth = 2.0f,
        cap = androidx.compose.ui.graphics.StrokeCap.Round)
}

/** Steaming Bulgarian gyuveche (гювече): Trojan glazed clay pot, tilted lid, melted sirene, egg & peppers. */
fun androidx.compose.ui.graphics.drawscope.DrawScope.drawGyuveche(time: Float) {
    val w = size.width; val h = size.height
    val sz = { a: Float, b: Float -> androidx.compose.ui.geometry.Size(a, b) }

    // --- Tilted clay lid resting behind-right ---
    val lidCx = w * .76f; val lidCy = h * .46f
    drawOval(Color(0x44120804), Offset(w * .56f, h * .58f), sz(w * .40f, h * .24f))
    drawOval(Brush.linearGradient(listOf(Color(0xFFA85426), Color(0xFF6B2F14), Color(0xFF471C0B)),
        start = Offset(w * .56f, h * .26f), end = Offset(w * .96f, h * .66f)),
        Offset(w * .56f, h * .26f), sz(w * .40f, h * .40f))
    // Troyan stripes on lid
    drawArc(Color(0xFFF3E6C8), -55f, 120f, false, Offset(w * .60f, h * .30f), sz(w * .32f, h * .32f),
        style = androidx.compose.ui.graphics.drawscope.Stroke(1.8f))
    drawArc(Color(0xFF2E6B3E), -45f, 105f, false, Offset(w * .63f, h * .33f), sz(w * .26f, h * .26f),
        style = androidx.compose.ui.graphics.drawscope.Stroke(1.5f))
    // lid knob
    drawCircle(Color(0xFF5A2410), w * .055f, Offset(lidCx + w * .04f, lidCy - h * .04f))
    drawCircle(Color(0xFFC4733B), w * .038f, Offset(lidCx + w * .035f, lidCy - h * .05f))

    // --- Main Trojan clay gyuveche pot ---
    val potL = w * .08f; val potR = w * .72f; val potW = potR - potL
    val potTop = h * .40f; val potBot = h * .92f; val potH = potBot - potTop
    // shadow
    drawOval(Color(0x66120804), Offset(potL - w * .02f, potBot - h * .10f), sz(potW * 1.06f, h * .18f))
    // side lug handles (ушички)
    drawOval(Color(0xFF7B3818), Offset(potL - w * .05f, potTop + potH * .24f), sz(w * .10f, h * .15f))
    drawOval(Color(0xFF622A11), Offset(potR - w * .05f, potTop + potH * .24f), sz(w * .10f, h * .15f))
    // rounded clay belly
    val belly = androidx.compose.ui.graphics.Path().apply {
        moveTo(potL, potTop + h * .06f)
        cubicTo(potL - w * .05f, potTop + potH * .72f, potL + potW * .16f, potBot, potL + potW * .50f, potBot)
        cubicTo(potL + potW * .84f, potBot, potR + w * .05f, potTop + potH * .72f, potR, potTop + h * .06f)
        close()
    }
    drawPath(belly, Brush.horizontalGradient(listOf(Color(0xFF682E14), Color(0xFFAE5A2B), Color(0xFF8C411D), Color(0xFF4A1F0C)),
        startX = potL, endX = potR))
    // iconic Troyan wavy glaze stripes across pot belly
    val waveY = potTop + potH * .52f
    drawArc(Color(0xFFF3E6C8), 16f, 148f, false, Offset(potL + w * .02f, waveY - h * .14f), sz(potW - w * .04f, h * .24f),
        style = androidx.compose.ui.graphics.drawscope.Stroke(2.2f))
    drawArc(Color(0xFF2E6B3E), 20f, 140f, false, Offset(potL + w * .04f, waveY - h * .07f), sz(potW - w * .08f, h * .22f),
        style = androidx.compose.ui.graphics.drawscope.Stroke(2.0f))
    drawArc(Color(0xFFE3B14B), 24f, 132f, false, Offset(potL + w * .06f, waveY - h * .01f), sz(potW - w * .12f, h * .20f),
        style = androidx.compose.ui.graphics.drawscope.Stroke(1.6f))
    // glaze rim & hot stew filling
    drawOval(Color(0xFFC26E38), Offset(potL - w * .01f, potTop - h * .04f), sz(potW + w * .02f, h * .24f))
    val inL = potL + w * .04f; val inT = potTop - h * .01f; val inW = potW - w * .08f; val inH = h * .18f
    drawOval(Brush.radialGradient(listOf(Color(0xFFD64522), Color(0xFF9C2412)),
        center = Offset(inL + inW * .5f, inT + inH * .5f), radius = inW * .55f), Offset(inL, inT), sz(inW, inH))
    // melted sirene chunks, green/red pepper strips & sunny baked egg
    drawOval(Color(0xFFF9EED8), Offset(inL + inW * .12f, inT + inH * .28f), sz(inW * .24f, inH * .44f))
    drawOval(Color(0xFFF5E6C6), Offset(inL + inW * .66f, inT + inH * .22f), sz(inW * .22f, inH * .38f))
    drawLine(Color(0xFF3E8438), Offset(inL + inW * .16f, inT + inH * .68f), Offset(inL + inW * .34f, inT + inH * .76f),
        strokeWidth = 2.4f, cap = androidx.compose.ui.graphics.StrokeCap.Round)
    drawLine(Color(0xFF3E8438), Offset(inL + inW * .64f, inT + inH * .66f), Offset(inL + inW * .82f, inT + inH * .56f),
        strokeWidth = 2.2f, cap = androidx.compose.ui.graphics.StrokeCap.Round)
    // baked egg in center
    drawOval(Color(0xFFFFFBF2), Offset(inL + inW * .33f, inT + inH * .22f), sz(inW * .36f, inH * .58f))
    drawCircle(Color(0xFFF4A81D), inH * .26f, Offset(inL + inW * .51f, inT + inH * .50f))
    drawCircle(Color(0x99FFF8DC), inH * .09f, Offset(inL + inW * .48f, inT + inH * .43f))
    // chopped parsley specks
    drawCircle(Color(0xFF2E7832), 1.4f, Offset(inL + inW * .30f, inT + inH * .42f))
    drawCircle(Color(0xFF2E7832), 1.4f, Offset(inL + inW * .68f, inT + inH * .44f))
    drawCircle(Color(0xFF2E7832), 1.3f, Offset(inL + inW * .44f, inT + inH * .76f))

    // --- Animated rising steam wisps ---
    for (k in 0..2) {
        val phase = (time + k / 3f) % 1f
        val x0 = potL + potW * (.28f + .22f * k); val y0 = potTop - h * .02f
        val steam = androidx.compose.ui.graphics.Path()
        for (i in 0..10) {
            val f = i / 10f
            val sx = x0 + w * .04f * kotlin.math.sin((f * 5.5f + phase * 6.283f + k * 1.4f).toDouble()).toFloat()
            val sy = y0 - f * h * .34f - phase * h * .05f
            if (i == 0) steam.moveTo(sx, sy) else steam.lineTo(sx, sy)
        }
        drawPath(steam, Color(0xFFFFF6E6).copy(alpha = .38f * (1f - phase) + .06f),
            style = androidx.compose.ui.graphics.drawscope.Stroke(2.0f, cap = androidx.compose.ui.graphics.StrokeCap.Round))
    }
}

/** Fresh Bulgarian Shopska salad (шопска салата) in a Trojan glazed clay bowl. */
fun androidx.compose.ui.graphics.drawscope.DrawScope.drawShopskaSalad() {
    val w = size.width; val h = size.height
    val sz = { a: Float, b: Float -> androidx.compose.ui.geometry.Size(a, b) }
    val bL = w * .06f; val bR = w * .94f; val bW = bR - bL
    val rimY = h * .44f; val botY = h * .92f
    // table shadow
    drawOval(Color(0x5A120804), Offset(bL + w * .04f, botY - h * .14f), sz(bW * .92f, h * .20f))
    // shallow clay bowl body
    val bowl = androidx.compose.ui.graphics.Path().apply {
        moveTo(bL, rimY)
        cubicTo(bL + w * .04f, h * .78f, w * .26f, botY, w * .50f, botY)
        cubicTo(w * .74f, botY, bR - w * .04f, h * .78f, bR, rimY)
        close()
    }
    drawPath(bowl, Brush.horizontalGradient(listOf(Color(0xFF6B3116), Color(0xFFAD592A), Color(0xFF8A3F1C), Color(0xFF4D200D)),
        startX = bL, endX = bR))
    // Trojan stripe accent along the bowl side
    drawArc(Color(0xFFF3E6C8), 18f, 144f, false, Offset(bL + w * .04f, h * .52f), sz(bW - w * .08f, h * .28f),
        style = androidx.compose.ui.graphics.drawscope.Stroke(2.0f))
    drawArc(Color(0xFF2E6B3E), 22f, 136f, false, Offset(bL + w * .07f, h * .58f), sz(bW - w * .14f, h * .24f),
        style = androidx.compose.ui.graphics.drawscope.Stroke(1.6f))
    // bowl rim & dark interior
    drawOval(Color(0xFFC4733B), Offset(bL, rimY - h * .14f), sz(bW, h * .28f))
    drawOval(Color(0xFF4A2010), Offset(bL + w * .04f, rimY - h * .11f), sz(bW - w * .08f, h * .22f))
    // diced red tomatoes & fresh green cucumber slices around the bowl
    val tomatoes = listOf(
        Offset(w * .24f, h * .44f), Offset(w * .42f, h * .48f), Offset(w * .66f, h * .46f),
        Offset(w * .76f, h * .42f), Offset(w * .32f, h * .38f), Offset(w * .58f, h * .37f),
    )
    tomatoes.forEach { pt ->
        drawCircle(Color(0xFFD63226), w * .072f, pt)
        drawCircle(Color(0xFFFF7A6A).copy(alpha = .5f), w * .025f, Offset(pt.x - 1.5f, pt.y - 1.5f))
    }
    val cucumbers = listOf(
        Offset(w * .19f, h * .40f), Offset(w * .52f, h * .49f), Offset(w * .80f, h * .40f), Offset(w * .38f, h * .35f),
    )
    cucumbers.forEach { pt ->
        drawCircle(Color(0xFF3E8C36), w * .062f, pt)
        drawCircle(Color(0xFFA7DA88), w * .040f, pt)
    }
    // fluffy snowy mound of grated Bulgarian sirene (настъргано сирене)
    val cheese = androidx.compose.ui.graphics.Path().apply {
        moveTo(w * .20f, h * .42f)
        quadraticTo(w * .36f, h * .14f, w * .50f, h * .15f)
        quadraticTo(w * .64f, h * .14f, w * .80f, h * .42f)
        quadraticTo(w * .50f, h * .52f, w * .20f, h * .42f)
        close()
    }
    drawPath(cheese, Brush.verticalGradient(listOf(Color(0xFFFFFDF8), Color(0xFFF5ECD8), Color(0xFFE2D4B8)), startY = h * .14f, endY = h * .48f))
    // subtle grated texture flecks on the sirene mound
    for (k in 0..8) {
        val fx = w * (.30f + ((k * 17) % 9) * .045f)
        val fy = h * (.24f + ((k * 13) % 7) * .032f)
        drawLine(Color(0x44B8A88A), Offset(fx, fy), Offset(fx + w * .04f, fy + h * .02f), strokeWidth = 1.1f)
    }
    // fresh parsley leaves & glossy Kalamata olive on top
    drawOval(Color(0xFF2E7D32), Offset(w * .53f, h * .12f), sz(w * .12f, h * .09f))
    drawOval(Color(0xFF3B9A3E), Offset(w * .36f, h * .13f), sz(w * .11f, h * .08f))
    drawOval(Color(0xFF241620), Offset(w * .44f, h * .11f), sz(w * .13f, h * .12f))
    drawOval(Color(0x88E8D4E8), Offset(w * .47f, h * .13f), sz(w * .04f, h * .035f))
}

/** Warm Bulgarian mehana interior behind the table: dark timber beams and soft hearth glow. */
fun androidx.compose.ui.graphics.drawscope.DrawScope.mehanaBackdrop() {
    val w = size.width; val h = size.height
    // subtle vertical oak wall planks
    val plankW = 54.dp.toPx()
    var x = 0f
    while (x < w) {
        drawLine(Color(0x28000000), Offset(x, 0f), Offset(x, h), strokeWidth = 2f)
        drawLine(Color(0x12E8B56A), Offset(x + 2f, 0f), Offset(x + 2f, h), strokeWidth = 1f)
        x += plankW
    }
    // warm overhead timber beam shadow
    drawRect(Brush.verticalGradient(listOf(Color(0x66120703), Color.Transparent), startY = 0f, endY = h * .12f),
        size = androidx.compose.ui.geometry.Size(w, h * .12f))
}

/**
 * Traditional red Bulgarian woven tablecloth (битова покривка) draped over the
 * oak mehana table: deep crimson woven cloth, subtle linen cross-hatch, fringed
 * top & bottom edges, and classic folk striped border bands with shevitsa diamonds.
 */
fun androidx.compose.ui.graphics.drawscope.DrawScope.shevitsaBorder() {
    val w = size.width; val h = size.height
    val sz = { a: Float, b: Float -> androidx.compose.ui.geometry.Size(a, b) }
    val padX = 24.dp.toPx().coerceAtMost(w * .12f)
    val padY = 22.dp.toPx().coerceAtMost(h * .12f)
    val left = padX; val top = padY
    val cw = w - 2 * padX; val ch = h - 2 * padY
    if (cw <= 20f || ch <= 20f) return
    val right = left + cw; val bottom = top + ch
    val cr = androidx.compose.ui.geometry.CornerRadius(6.dp.toPx(), 6.dp.toPx())

    // soft drop shadow onto the oak planks
    drawRoundRect(Color(0x66100603), Offset(left + 2.dp.toPx(), top + 3.dp.toPx()), sz(cw, ch), cornerRadius = cr)

    // short woven fringe tassels along top and bottom cloth edges
    val fringeLen = 5.dp.toPx()
    val fringeStep = 4.dp.toPx()
    var fx = left + 8.dp.toPx(); var fi = 0
    while (fx < right - 8.dp.toPx()) {
        val fc = if (fi % 3 == 0) Color(0xBB9E1E24) else Color(0xCCF2E2C4)
        drawLine(fc, Offset(fx, top), Offset(fx, top - fringeLen), strokeWidth = 1.4f)
        drawLine(fc, Offset(fx, bottom), Offset(fx, bottom + fringeLen), strokeWidth = 1.4f)
        fx += fringeStep; fi++
    }

    // deep Bulgarian madder-red woven tablecloth base
    drawRoundRect(
        Brush.radialGradient(
            listOf(Color(0xFF9E2125), Color(0xFF84171B), Color(0xFF661014)),
            center = Offset(w * .5f, h * .5f),
            radius = maxOf(cw, ch) * .68f,
        ),
        Offset(left, top), sz(cw, ch), cornerRadius = cr,
    )

    // subtle cross-woven linen/wool thread texture
    val weaveStep = 6.dp.toPx()
    var wx = left + weaveStep
    while (wx < right - 2f) {
        drawLine(Color(0x10000000), Offset(wx, top + 2f), Offset(wx, bottom - 2f), strokeWidth = 1f)
        wx += weaveStep
    }
    var wy = top + weaveStep
    while (wy < bottom - 2f) {
        drawLine(Color(0x0DFFE8C2), Offset(left + 2f, wy), Offset(right - 2f, wy), strokeWidth = 1f)
        wy += weaveStep
    }

    // faint central traditional rosette diamond watermark (low contrast so trick cards pop)
    val cx = w * .5f; val cy = h * .5f
    val wr = minOf(cw, ch) * .16f
    val watermark = androidx.compose.ui.graphics.Path().apply {
        moveTo(cx, cy - wr); lineTo(cx + wr, cy); lineTo(cx, cy + wr); lineTo(cx - wr, cy); close()
    }
    drawPath(watermark, Color(0x16F4E4C4), style = androidx.compose.ui.graphics.drawscope.Stroke(2.dp.toPx()))
    val wr2 = wr * .55f
    val watermark2 = androidx.compose.ui.graphics.Path().apply {
        moveTo(cx, cy - wr2); lineTo(cx + wr2, cy); lineTo(cx, cy + wr2); lineTo(cx - wr2, cy); close()
    }
    drawPath(watermark2, Color(0x14D9A443), style = androidx.compose.ui.graphics.drawscope.Stroke(1.5.dp.toPx()))

    // classic Bulgarian folk stripe bands (ивици + шевица) along top and bottom of the tablecloth
    val gold = Color(0xFFDDA843)
    val black = Color(0xFF1F120E)
    val cream = Color(0xFFF3E4C6)
    val red = Color(0xFFA41D24)
    val green = Color(0xFF286238)

    fun drawFolkBand(baseY: Float, dir: Float) {
        // dir = +1 goes downward from top edge; dir = -1 goes upward from bottom edge
        fun stripe(offsetDp: Float, thickDp: Float, color: Color) {
            val thick = thickDp.dp.toPx()
            val y = if (dir > 0f) baseY + offsetDp.dp.toPx() else baseY - offsetDp.dp.toPx() - thick
            drawRect(color, Offset(left + 3.dp.toPx(), y), sz(cw - 6.dp.toPx(), thick))
        }
        stripe(5f, 1.5f, gold)
        stripe(7.5f, 3.0f, black)
        // cream stitch dashes inside the black band
        val dashY = if (dir > 0f) baseY + 9.0.dp.toPx() else baseY - 9.0.dp.toPx()
        var dx = left + 10.dp.toPx()
        while (dx < right - 12.dp.toPx()) {
            drawLine(cream.copy(alpha = .75f), Offset(dx, dashY), Offset(dx + 3.dp.toPx(), dashY), strokeWidth = 1.2f)
            dx += 8.dp.toPx()
        }
        // cream embroidery band carrying red & green shevitsa diamonds
        stripe(11.5f, 8.5f, cream)
        val midY = if (dir > 0f) baseY + 15.75.dp.toPx() else baseY - 15.75.dp.toPx()
        val dStep = 13.dp.toPx()
        val dr = 3.6.dp.toPx()
        var sx = left + 14.dp.toPx(); var idx = 0
        while (sx < right - 14.dp.toPx()) {
            val col = if (idx % 2 == 0) red else green
            val dp = androidx.compose.ui.graphics.Path().apply {
                moveTo(sx, midY - dr); lineTo(sx + dr, midY); lineTo(sx, midY + dr); lineTo(sx - dr, midY); close()
            }
            drawPath(dp, col)
            drawCircle(gold, 1.2.dp.toPx(), Offset(sx, midY))
            if (sx + dStep * .5f < right - 14.dp.toPx()) {
                drawCircle(black, 1.0.dp.toPx(), Offset(sx + dStep * .5f, midY))
            }
            sx += dStep; idx++
        }
        stripe(21.0f, 2.8f, green)
        stripe(24.8f, 1.5f, black)
        stripe(27.0f, 1.2f, gold)
    }
    drawFolkBand(top, +1f)
    drawFolkBand(bottom, -1f)

    // subtle vertical side trim bands framing left & right edges of the cloth
    val sideTop = top + 29.dp.toPx(); val sideH = (bottom - 29.dp.toPx() - sideTop).coerceAtLeast(0f)
    if (sideH > 8f) {
        for (sideX in listOf(left + 6.dp.toPx(), right - 11.dp.toPx())) {
            drawRect(gold.copy(alpha = .75f), Offset(sideX, sideTop), sz(1.2.dp.toPx(), sideH))
            drawRect(green.copy(alpha = .85f), Offset(sideX + 2.dp.toPx(), sideTop), sz(2.dp.toPx(), sideH))
            drawRect(cream.copy(alpha = .75f), Offset(sideX + 4.8.dp.toPx(), sideTop), sz(1.2.dp.toPx(), sideH))
        }
    }

    // fine stitched outer cloth edge
    drawRoundRect(cream.copy(alpha = .35f), Offset(left + 1.5.dp.toPx(), top + 1.5.dp.toPx()),
        sz(cw - 3.dp.toPx(), ch - 3.dp.toPx()), cornerRadius = cr,
        style = androidx.compose.ui.graphics.drawscope.Stroke(1.dp.toPx()))
}

