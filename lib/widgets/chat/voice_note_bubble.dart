import 'dart:async';

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:audioplayers/audioplayers.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

/// Compact, theme-aware voice note player bubble.
/// Ensures only one voice note plays at a time across the app.
class VoiceNoteBubble extends StatefulWidget {
  final ParsedVoiceMessage voice;
  final bool isSentByMe;
  final String seenDot;

  const VoiceNoteBubble({
    super.key,
    required this.voice,
    required this.isSentByMe,
    this.seenDot = '',
  });

  @override
  State<VoiceNoteBubble> createState() => _VoiceNoteBubbleState();
}

class _VoiceNoteBubbleState extends State<VoiceNoteBubble> {
  static _VoiceNoteBubbleState? _activeState;

  late final AudioPlayer _player;
  StreamSubscription<PlayerState>? _stateSub;
  StreamSubscription<Duration>? _posSub;
  StreamSubscription<Duration>? _durSub;

  PlayerState _playerState = PlayerState.stopped;
  Duration _position = Duration.zero;
  Duration _duration = Duration.zero;
  bool _loading = false;
  bool _hasError = false;

  static const int _barCount = 22;

  @override
  void initState() {
    super.initState();
    _player = AudioPlayer();
    if (widget.voice.durationSeconds > 0) {
      _duration = Duration(seconds: widget.voice.durationSeconds);
    }

    _stateSub = _player.onPlayerStateChanged.listen((state) {
      if (!mounted) return;
      setState(() {
        _playerState = state;
        if (state == PlayerState.playing || state == PlayerState.paused) {
          _loading = false;
        }
        if (state == PlayerState.completed) {
          _position = Duration.zero;
          _loading = false;
          if (_activeState == this) _activeState = null;
        }
      });
    });

    _posSub = _player.onPositionChanged.listen((pos) {
      if (!mounted) return;
      setState(() => _position = pos);
    });

    _durSub = _player.onDurationChanged.listen((dur) {
      if (!mounted || dur <= Duration.zero) return;
      setState(() => _duration = dur);
    });
  }

  @override
  void dispose() {
    if (_activeState == this) _activeState = null;
    _stateSub?.cancel();
    _posSub?.cancel();
    _durSub?.cancel();
    _player.dispose();
    super.dispose();
  }

  Future<void> _pauseFromOutside() async {
    try {
      await _player.pause();
    } catch (_) {}
  }

  Future<void> _togglePlay() async {
    HapticFeedback.selectionClick();
    if (_playerState == PlayerState.playing) {
      await _player.pause();
      if (_activeState == this) _activeState = null;
      return;
    }

    if (_activeState != null && _activeState != this) {
      await _activeState!._pauseFromOutside();
    }
    _activeState = this;

    setState(() {
      _hasError = false;
      _loading = true;
    });

    try {
      if (_playerState == PlayerState.paused && _position > Duration.zero) {
        await _player.resume();
      } else {
        await _player.play(UrlSource(widget.voice.audioUrl));
      }
    } catch (_) {
      if (!mounted) return;
      setState(() {
        _loading = false;
        _hasError = true;
      });
    }
  }

  Future<void> _seekToFraction(double fraction) async {
    if (_duration <= Duration.zero) return;
    final clamped = fraction.clamp(0.0, 1.0);
    final target = Duration(
      milliseconds: (_duration.inMilliseconds * clamped).round(),
    );
    try {
      await _player.seek(target);
      if (mounted) setState(() => _position = target);
    } catch (_) {}
  }

  List<double> _normalizedBars() {
    final wf = widget.voice.waveform;
    if (wf.length >= _barCount) {
      return List.generate(_barCount, (i) {
        final idx = (i * wf.length / _barCount).floor().clamp(0, wf.length - 1);
        return (wf[idx] / 100.0).clamp(0.18, 1.0);
      });
    }
    if (wf.isNotEmpty) {
      return List.generate(_barCount, (i) {
        final idx = (i * wf.length / _barCount).floor().clamp(0, wf.length - 1);
        return (wf[idx] / 100.0).clamp(0.18, 1.0);
      });
    }
    // Deterministic gentle fallback pattern when waveform wasn't sent.
    final seed = widget.voice.audioUrl.hashCode.abs();
    return List.generate(_barCount, (i) {
      final v = ((seed + i * 37) % 65) / 100.0 + 0.22;
      return v.clamp(0.22, 0.92);
    });
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final isPlaying = _playerState == PlayerState.playing;
    final progress = _duration.inMilliseconds > 0
        ? (_position.inMilliseconds / _duration.inMilliseconds).clamp(0.0, 1.0)
        : 0.0;

    final fgPrimary = c.isDark ? Colors.white : const Color(0xFF231A13);
    final fgMuted = c.isDark
        ? Colors.white.withValues(alpha: 0.42)
        : const Color(0xFF6B5847).withValues(alpha: 0.45);
    final activeBarColor = c.isDark
        ? (c.isAmoled ? Colors.white : kAccent)
        : kLightAppBar;
    final playBtnBg = c.isDark
        ? (c.isAmoled ? kAmoledButtonBg : kAccent.withValues(alpha: 0.22))
        : kLightAppBar;
    final playBtnFg = c.isDark ? Colors.white : const Color(0xFFFAF6F0);

    final bars = _normalizedBars();
    final activeSeconds = (isPlaying || _position > Duration.zero)
        ? _position.inSeconds
        : _duration.inSeconds;

    return SizedBox(
      width: 222,
      child: Row(
        children: [
          GestureDetector(
            onTap: _togglePlay,
            child: Container(
              width: 38,
              height: 38,
              decoration: BoxDecoration(
                color: playBtnBg,
                shape: BoxShape.circle,
              ),
              alignment: Alignment.center,
              child: _loading
                  ? SizedBox(
                      width: 16,
                      height: 16,
                      child: CircularProgressIndicator(
                        strokeWidth: 2,
                        valueColor: AlwaysStoppedAnimation<Color>(playBtnFg),
                      ),
                    )
                  : Icon(
                      _hasError
                          ? Icons.refresh_rounded
                          : (isPlaying
                              ? Icons.pause_rounded
                              : Icons.play_arrow_rounded),
                      color: playBtnFg,
                      size: 22,
                    ),
            ),
          ),
          const SizedBox(width: 10),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: [
                LayoutBuilder(
                  builder: (_, constraints) {
                    return GestureDetector(
                      behavior: HitTestBehavior.opaque,
                      onTapDown: (d) {
                        if (constraints.maxWidth > 0) {
                          _seekToFraction(
                            d.localPosition.dx / constraints.maxWidth,
                          );
                        }
                      },
                      child: SizedBox(
                        height: 26,
                        child: Row(
                          mainAxisAlignment: MainAxisAlignment.spaceBetween,
                          crossAxisAlignment: CrossAxisAlignment.center,
                          children: List.generate(_barCount, (i) {
                            final filled = (i + 0.5) / _barCount <= progress;
                            return Container(
                              width: 3,
                              height: 24 * bars[i],
                              decoration: BoxDecoration(
                                color: filled ? activeBarColor : fgMuted,
                                borderRadius: BorderRadius.circular(2),
                              ),
                            );
                          }),
                        ),
                      ),
                    );
                  },
                ),
                const SizedBox(height: 2),
                Row(
                  children: [
                    Text(
                      _hasError
                          ? 'Tap to retry'
                          : MessageParser.formatDuration(activeSeconds),
                      style: GoogleFonts.exo2(
                        fontSize: 10.5,
                        fontWeight: FontWeight.w500,
                        color: _hasError
                            ? const Color(0xFFD96B6B)
                            : fgPrimary.withValues(alpha: 0.72),
                      ),
                    ),
                    const Spacer(),
                    if (widget.seenDot.isNotEmpty)
                      Text(
                        widget.seenDot,
                        style: GoogleFonts.exo2(
                          fontSize: 9,
                          color: fgPrimary.withValues(alpha: 0.65),
                        ),
                      ),
                  ],
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}
