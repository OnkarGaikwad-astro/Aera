import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';

class WallpaperPresets {
  WallpaperPresets._();

  static const String none = '';
  static const String planet = 'asset:assets/images/planet.jpg';
  static const String deepCosmos = 'preset:deep_cosmos';
  static const String midnightTeal = 'preset:midnight_teal';
  static const String auroraBlue = 'preset:aurora_blue';
  static const String slateNoir = 'preset:slate_noir';
  static const String warmDusk = 'preset:warm_dusk';

  static const List<({String id, String label})> all = [
    (id: none, label: 'Default'),
    (id: planet, label: 'Planet'),
    (id: deepCosmos, label: 'Cosmos'),
    (id: midnightTeal, label: 'Teal'),
    (id: auroraBlue, label: 'Aurora'),
    (id: slateNoir, label: 'Noir'),
    (id: warmDusk, label: 'Dusk'),
  ];

  static BoxDecoration? decorationFor(String value) {
    return switch (value) {
      deepCosmos => const BoxDecoration(
          gradient: LinearGradient(
            begin: Alignment.topLeft,
            end: Alignment.bottomRight,
            colors: [Color(0xFF0E1D3B), Color(0xFF090C18), Color(0xFF141B38)],
          ),
        ),
      midnightTeal => const BoxDecoration(
          gradient: LinearGradient(
            begin: Alignment.topCenter,
            end: Alignment.bottomCenter,
            colors: [Color(0xFF0B2530), Color(0xFF08141E), Color(0xFF0C222B)],
          ),
        ),
      auroraBlue => const BoxDecoration(
          gradient: LinearGradient(
            begin: Alignment.topRight,
            end: Alignment.bottomLeft,
            colors: [Color(0xFF142D5C), Color(0xFF0D1D3B), Color(0xFF12364A)],
          ),
        ),
      slateNoir => const BoxDecoration(
          gradient: LinearGradient(
            begin: Alignment.topCenter,
            end: Alignment.bottomCenter,
            colors: [Color(0xFF14161D), Color(0xFF0B0C10)],
          ),
        ),
      warmDusk => const BoxDecoration(
          gradient: LinearGradient(
            begin: Alignment.topLeft,
            end: Alignment.bottomRight,
            colors: [Color(0xFF281B2E), Color(0xFF101324), Color(0xFF1C2738)],
          ),
        ),
      _ => null,
    };
  }
}

class WallpaperBackground extends StatefulWidget {
  final String value;
  final double scrimOpacity;
  final Widget child;

  const WallpaperBackground({
    super.key,
    required this.value,
    this.scrimOpacity = 0.42,
    required this.child,
  });

  @override
  State<WallpaperBackground> createState() => _WallpaperBackgroundState();
}

class _WallpaperBackgroundState extends State<WallpaperBackground> {
  String _lastEncoded = '';
  Uint8List? _cachedBytes;

  void _syncBytes(String val) {
    if (!val.startsWith('img:')) {
      _lastEncoded = '';
      _cachedBytes = null;
      return;
    }
    if (val == _lastEncoded) return;
    _lastEncoded = val;
    try {
      _cachedBytes = base64Decode(val.substring(4));
    } catch (_) {
      _cachedBytes = null;
    }
  }

  @override
  Widget build(BuildContext context) {
    final val = widget.value;
    if (val.isEmpty) return widget.child;

    final isDark = Theme.of(context).brightness == Brightness.dark;
    final presetDeco = WallpaperPresets.decorationFor(val);
    if (presetDeco != null) {
      return DecoratedBox(
        decoration: presetDeco,
        child: widget.child,
      );
    }

    _syncBytes(val);

    final mq = MediaQuery.of(context);
    final decodeW = (mq.size.width * mq.devicePixelRatio).round().clamp(480, 1440);

    Widget? bgImage;
    if (val.startsWith('asset:')) {
      bgImage = Image.asset(
        val.substring(6),
        fit: BoxFit.cover,
        gaplessPlayback: true,
        cacheWidth: decodeW,
        errorBuilder: (_, _, _) => const SizedBox.shrink(),
      );
    } else if (_cachedBytes != null) {
      bgImage = Image.memory(
        _cachedBytes!,
        fit: BoxFit.cover,
        gaplessPlayback: true,
        cacheWidth: decodeW,
        errorBuilder: (_, _, _) => const SizedBox.shrink(),
      );
    }

    if (bgImage == null) return widget.child;

    // Anchor the wallpaper to full viewport height so opening the keyboard
    // never causes BoxFit.cover to rescale/zoom the image.
    final fullHeight = mq.size.height;

    return ClipRect(
      child: Stack(
        fit: StackFit.expand,
        children: [
          Positioned.fill(
            child: ColoredBox(
              color: isDark ? const Color(0xFF070A14) : const Color(0xFF141926),
            ),
          ),
          Positioned(
            top: 0,
            left: 0,
            right: 0,
            height: fullHeight,
            child: bgImage,
          ),
          ColoredBox(
            color: const Color(0xFF070A14).withValues(
              alpha: isDark
                  ? widget.scrimOpacity.clamp(0.0, 0.36)
                  : (widget.scrimOpacity * 0.38).clamp(0.0, 0.18),
            ),
          ),
          widget.child,
        ],
      ),
    );
  }
}
