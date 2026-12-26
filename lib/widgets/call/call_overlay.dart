import 'dart:ui';

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/call_service.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:cached_network_image/cached_network_image.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_webrtc/flutter_webrtc.dart';
import 'package:google_fonts/google_fonts.dart';

class CallOverlay extends StatefulWidget {
  const CallOverlay({super.key});

  @override
  State<CallOverlay> createState() => _CallOverlayState();
}

class _CallOverlayState extends State<CallOverlay> {
  bool _showQuickReplies = false;

  // Cohesive Aera-matched call accents (muted, natural — never neon)
  static const _acceptColor = Color(0xFF22A06B);
  static const _declineColor = Color(0xFFD14343);
  static const _holdColor = Color(0xFFD9A441);
  static const _panelColor = Color(0xFF101C36);

  static const List<String> _quickReplies = [
    "I'll call you back shortly",
    'Busy right now, text me?',
    'In a meeting, call later',
    'On my way',
  ];

  String _formatDuration(int totalSeconds) {
    final h = totalSeconds ~/ 3600;
    final m = ((totalSeconds % 3600) ~/ 60).toString().padLeft(2, '0');
    final s = (totalSeconds % 60).toString().padLeft(2, '0');
    if (h > 0) return '$h:$m:$s';
    return '$m:$s';
  }

  @override
  Widget build(BuildContext context) {
    return ValueListenableBuilder<CallSessionState>(
      valueListenable: CallService.instance.session,
      builder: (context, state, _) {
        if (!state.isActive) {
          _showQuickReplies = false;
          return const SizedBox.shrink();
        }
        if (state.status != CallStatus.incomingRinging && _showQuickReplies) {
          _showQuickReplies = false;
        }

        final renderers = CallService.instance.activeRemoteRenderers;

        return ValueListenableBuilder<bool>(
          valueListenable: CallService.instance.isMinimized,
          builder: (_, minimized, _) => Stack(
            children: [
              // Hidden 1x1 renderers so Web browsers play remote audio tracks.
              if (renderers.isNotEmpty)
                Positioned(
                  width: 1,
                  height: 1,
                  child: Opacity(
                    opacity: 0.01,
                    child: Row(
                      children: renderers
                          .map(
                            (r) => SizedBox(
                              width: 1,
                              height: 1,
                              child: RTCVideoView(r),
                            ),
                          )
                          .toList(),
                    ),
                  ),
                ),
              if (minimized && state.status != CallStatus.incomingRinging)
                _buildMinimizedBanner(state)
              else
                _buildFullScreenCall(state),
            ],
          ),
        );
      },
    );
  }

  Widget _buildBackground(String avatarUrl, {required bool isDark}) {
    return Stack(
      fit: StackFit.expand,
      children: [
        DecoratedBox(
          decoration: BoxDecoration(
            gradient: LinearGradient(
              begin: Alignment.topLeft,
              end: Alignment.bottomRight,
              colors: isDark
                  ? const [
                      Color(0xFF0E1D3B),
                      kBackground,
                      Color(0xFF0C1E28),
                    ]
                  : const [
                      Color(0xFFF7F1E7),
                      kLightBackground,
                      Color(0xFFDFCEB8),
                    ],
            ),
          ),
        ),
        // Subtle blurred contact photo blending into the palette
        if (avatarUrl.startsWith('http'))
          ImageFiltered(
            imageFilter: ImageFilter.blur(sigmaX: 70, sigmaY: 70),
            child: Opacity(
              opacity: isDark ? 0.36 : 0.22,
              child: CachedNetworkImage(
                imageUrl: avatarUrl,
                fit: BoxFit.cover,
                errorWidget: (_, _, _) => const SizedBox.shrink(),
              ),
            ),
          ),
        DecoratedBox(
          decoration: BoxDecoration(
            gradient: LinearGradient(
              begin: Alignment.topCenter,
              end: Alignment.bottomCenter,
              stops: const [0.0, 0.44, 1.0],
              colors: isDark
                  ? [
                      kPrimary.withValues(alpha: 0.48),
                      kBackground.withValues(alpha: 0.36),
                      kBackground.withValues(alpha: 0.88),
                    ]
                  : [
                      const Color(0xFFFAF6F0).withValues(alpha: 0.56),
                      kLightBackground.withValues(alpha: 0.36),
                      const Color(0xFFDCCBB4).withValues(alpha: 0.82),
                    ],
            ),
          ),
        ),
        // Quiet atmospheric highlight near top center
        Align(
          alignment: const Alignment(0, -0.58),
          child: IgnorePointer(
            child: Container(
              width: 300,
              height: 300,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                gradient: RadialGradient(
                  colors: [
                    (isDark ? kAccent : const Color(0xFFB5935A))
                        .withValues(alpha: isDark ? 0.14 : 0.18),
                    Colors.transparent,
                  ],
                ),
              ),
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildMinimizedBanner(CallSessionState state) {
    final c = AppThemeColors.of(context);
    final isHold = state.isOnHold;
    final isConnected = state.status == CallStatus.connected;
    final statusColor = isHold
        ? _holdColor
        : (isConnected
            ? (c.isDark ? kPendingBubbleColor : const Color(0xFF22A06B))
            : c.textSecondary);

    final statusLabel = isHold
        ? 'On hold'
        : switch (state.status) {
            CallStatus.outgoingRinging => 'Ringing…',
            CallStatus.connecting => 'Connecting…',
            CallStatus.connected => _formatDuration(state.elapsedSeconds),
            _ => '',
          };

    return Positioned(
      top: 0,
      left: 0,
      right: 0,
      child: SafeArea(
        bottom: false,
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 440),
            child: Padding(
              padding: const EdgeInsets.fromLTRB(12, 8, 12, 0),
              child: Material(
                color: (c.isDark ? _panelColor : kLightSurface)
                    .withValues(alpha: 0.96),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(16),
                  side: BorderSide(color: c.border, width: 1),
                ),
                elevation: 10,
                shadowColor: (c.isDark ? Colors.black : const Color(0xFF2C2017))
                    .withValues(alpha: c.isDark ? 0.50 : 0.18),
                child: InkWell(
                  borderRadius: BorderRadius.circular(16),
                  onTap: () => CallService.instance.expandCall(),
                  child: Padding(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 10,
                      vertical: 8,
                    ),
                    child: Row(
                      children: [
                        UserAvatar(
                          imageUrl: state.avatarUrl,
                          size: 38,
                          borderRadius: 11,
                        ),
                        const SizedBox(width: 11),
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Text(
                                state.title,
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: GoogleFonts.josefinSans(
                                  color: c.textPrimary,
                                  fontSize: 15,
                                  fontWeight: FontWeight.w600,
                                ),
                              ),
                              Text(
                                statusLabel,
                                style: GoogleFonts.exo2(
                                  color: statusColor,
                                  fontSize: 12,
                                  fontWeight: FontWeight.w600,
                                  fontFeatures: const [
                                    FontFeature.tabularFigures(),
                                  ],
                                ),
                              ),
                            ],
                          ),
                        ),
                        _BareIconButton(
                          icon: state.isMuted
                              ? Icons.mic_off_rounded
                              : Icons.mic_rounded,
                          color: state.isMuted
                              ? (c.isDark ? kAccent : kLightAppBar)
                              : c.textPrimary,
                          size: 20,
                          onTap: () {
                            HapticFeedback.selectionClick();
                            CallService.instance.toggleMute();
                          },
                        ),
                        const SizedBox(width: 6),
                        Material(
                          color: _declineColor,
                          borderRadius: BorderRadius.circular(11),
                          child: InkWell(
                            borderRadius: BorderRadius.circular(11),
                            onTap: () {
                              HapticFeedback.mediumImpact();
                              CallService.instance.endCall();
                            },
                            child: const SizedBox(
                              width: 34,
                              height: 34,
                              child: Icon(
                                Icons.call_end_rounded,
                                color: Colors.white,
                                size: 17,
                              ),
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildFullScreenCall(CallSessionState state) {
    final c = AppThemeColors.of(context);
    final isIncoming = state.status == CallStatus.incomingRinging;
    final isConnected = state.status == CallStatus.connected;

    final subtitle = state.isOnHold
        ? 'On hold'
        : switch (state.status) {
            CallStatus.incomingRinging =>
              state.isGroup ? 'Group voice call' : 'Incoming voice call',
            CallStatus.outgoingRinging => 'Ringing…',
            CallStatus.connecting => 'Connecting…',
            CallStatus.connected => _formatDuration(state.elapsedSeconds),
            CallStatus.idle => '',
          };

    final subtitleColor = state.isOnHold
        ? _holdColor
        : (isConnected
            ? (c.isDark ? kAccentVariant : const Color(0xFF22A06B))
            : c.textSecondary);

    return Positioned.fill(
      child: Material(
        color: c.background,
        child: Stack(
          fit: StackFit.expand,
          children: [
            _buildBackground(state.avatarUrl, isDark: c.isDark),
            SafeArea(
              child: Center(
                child: ConstrainedBox(
                  constraints: const BoxConstraints(maxWidth: 440),
                  child: Column(
                    children: [
                      // Clean top header
                      Padding(
                        padding: const EdgeInsets.fromLTRB(12, 8, 12, 0),
                        child: Row(
                          children: [
                            if (!isIncoming)
                              _BareIconButton(
                                icon: Icons.keyboard_arrow_down_rounded,
                                size: 28,
                                color: c.textPrimary,
                                onTap: () =>
                                    CallService.instance.minimizeCall(),
                              )
                            else
                              const SizedBox(width: 44),
                            Expanded(
                              child: Row(
                                mainAxisAlignment: MainAxisAlignment.center,
                                children: [
                                  Icon(
                                    state.isGroup
                                        ? Icons.groups_rounded
                                        : Icons.lock_outline_rounded,
                                    size: 13,
                                    color: c.textSecondary,
                                  ),
                                  const SizedBox(width: 6),
                                  Text(
                                    state.isGroup ? 'GROUP CALL' : 'AERA VOICE',
                                    style: GoogleFonts.exo2(
                                      color: c.textSecondary,
                                      fontSize: 11.5,
                                      fontWeight: FontWeight.w600,
                                      letterSpacing: 1.4,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                            if (!isIncoming)
                              _BareIconButton(
                                icon: Icons.chat_bubble_outline_rounded,
                                size: 20,
                                color: c.textPrimary,
                                onTap: () =>
                                    CallService.instance.minimizeCall(),
                              )
                            else
                              const SizedBox(width: 44),
                          ],
                        ),
                      ),

                      const Spacer(flex: 2),

                      // Signature Aera squircle avatar with refined tinted frame
                      Container(
                        padding: const EdgeInsets.all(5),
                        decoration: BoxDecoration(
                          borderRadius: BorderRadius.circular(38),
                          color: (c.isDark ? kSurface : kLightSurface)
                              .withValues(alpha: c.isDark ? 0.55 : 0.85),
                          border: Border.all(
                            color: kAccent.withValues(alpha: 0.24),
                            width: 1,
                          ),
                          boxShadow: [
                            BoxShadow(
                              color: Colors.black.withValues(alpha: 0.42),
                              blurRadius: 32,
                              offset: const Offset(0, 14),
                            ),
                          ],
                        ),
                        child: UserAvatar(
                          imageUrl: state.avatarUrl,
                          size: 142,
                          borderRadius: 33,
                        ),
                      ),

                      const SizedBox(height: 26),

                      // Contact / Group name using Aera's own Josefin Sans
                      Padding(
                        padding: const EdgeInsets.symmetric(horizontal: 28),
                        child: Text(
                          state.title,
                          textAlign: TextAlign.center,
                          maxLines: 2,
                          overflow: TextOverflow.ellipsis,
                          style: GoogleFonts.josefinSans(
                            color: kMessageText,
                            fontSize: 31,
                            fontWeight: FontWeight.w700,
                            letterSpacing: 0.1,
                            height: 1.15,
                          ),
                        ),
                      ),

                      const SizedBox(height: 8),

                      // Call status / timer using Exo 2 tabular figures
                      Text(
                        subtitle,
                        style: GoogleFonts.exo2(
                          color: subtitleColor,
                          fontSize: 16,
                          fontWeight:
                              isConnected ? FontWeight.w600 : FontWeight.w500,
                          letterSpacing: isConnected ? 0.5 : 0.2,
                          fontFeatures: const [
                            FontFeature.tabularFigures(),
                          ],
                        ),
                      ),

                      if (state.isMuted && !isIncoming) ...[
                        const SizedBox(height: 10),
                        Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Icon(
                              Icons.mic_off_rounded,
                              size: 14,
                              color: c.textSecondary,
                            ),
                            const SizedBox(width: 5),
                            Text(
                              'Microphone muted',
                              style: GoogleFonts.exo2(
                                color: c.textSecondary,
                                fontSize: 12.5,
                              ),
                            ),
                          ],
                        ),
                      ],

                      if (state.status != CallStatus.connected &&
                          state.status != CallStatus.incomingRinging &&
                          state.debugStatus.isNotEmpty) ...[
                        const SizedBox(height: 8),
                        Padding(
                          padding: const EdgeInsets.symmetric(horizontal: 28),
                          child: Text(
                            state.debugStatus,
                            textAlign: TextAlign.center,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: GoogleFonts.exo2(
                              color: (c.isDark ? kTextHint : kLightTextSecondary)
                                  .withValues(alpha: 0.85),
                              fontSize: 11,
                            ),
                          ),
                        ),
                      ],

                      if (state.isGroup && state.participants.isNotEmpty) ...[
                        const SizedBox(height: 22),
                        Padding(
                          padding: const EdgeInsets.symmetric(horizontal: 28),
                          child: Wrap(
                            spacing: 12,
                            runSpacing: 8,
                            alignment: WrapAlignment.center,
                            children: state.participants
                                .map(
                                  (p) => Row(
                                    mainAxisSize: MainAxisSize.min,
                                    children: [
                                      UserAvatar(
                                        imageUrl: p.avatarUrl,
                                        size: 22,
                                        borderRadius: 7,
                                      ),
                                      const SizedBox(width: 6),
                                      Text(
                                        p.name,
                                        style: GoogleFonts.josefinSans(
                                          color: c.textPrimary,
                                          fontSize: 13.5,
                                        ),
                                      ),
                                    ],
                                  ),
                                )
                                .toList(),
                          ),
                        ),
                      ],

                      const Spacer(flex: 3),

                      // Bottom controls
                      Padding(
                        padding: const EdgeInsets.fromLTRB(20, 0, 20, 30),
                        child: isIncoming
                            ? _buildIncomingControls()
                            : _buildActiveControls(state),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildIncomingControls() {
    final c = AppThemeColors.of(context);
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        AnimatedCrossFade(
          duration: const Duration(milliseconds: 200),
          crossFadeState: _showQuickReplies
              ? CrossFadeState.showFirst
              : CrossFadeState.showSecond,
          firstChild: Padding(
            padding: const EdgeInsets.only(bottom: 16),
            child: Container(
              width: double.infinity,
              decoration: BoxDecoration(
                color: (c.isDark ? _panelColor : kLightSurface)
                    .withValues(alpha: 0.96),
                borderRadius: BorderRadius.circular(18),
                border: Border.all(color: c.border, width: 1),
              ),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Padding(
                    padding: const EdgeInsets.fromLTRB(16, 12, 10, 6),
                    child: Row(
                      children: [
                        Text(
                          'Reply with message',
                          style: GoogleFonts.exo2(
                            color: c.textSecondary,
                            fontSize: 12,
                            fontWeight: FontWeight.w500,
                          ),
                        ),
                        const Spacer(),
                        _BareIconButton(
                          icon: Icons.close_rounded,
                          size: 18,
                          color: c.textSecondary,
                          tapSize: 30,
                          onTap: () =>
                              setState(() => _showQuickReplies = false),
                        ),
                      ],
                    ),
                  ),
                  for (var i = 0; i < _quickReplies.length; i++) ...[
                    if (i > 0)
                      Divider(
                        height: 1,
                        indent: 16,
                        endIndent: 16,
                        color: c.divider,
                      ),
                    InkWell(
                      onTap: () {
                        HapticFeedback.selectionClick();
                        final msg = _quickReplies[i];
                        setState(() => _showQuickReplies = false);
                        CallService.instance.declineWithMessage(msg);
                      },
                      borderRadius: i == _quickReplies.length - 1
                          ? const BorderRadius.vertical(
                              bottom: Radius.circular(18),
                            )
                          : BorderRadius.zero,
                      child: Padding(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 16,
                          vertical: 13,
                        ),
                        child: Row(
                          children: [
                            Expanded(
                              child: Text(
                                _quickReplies[i],
                                style: GoogleFonts.exo2(
                                  color: c.textPrimary,
                                  fontSize: 14,
                                ),
                              ),
                            ),
                            Icon(
                              Icons.arrow_forward_rounded,
                              size: 16,
                              color: c.textSecondary,
                            ),
                          ],
                        ),
                      ),
                    ),
                  ],
                ],
              ),
            ),
          ),
          secondChild: const SizedBox.shrink(),
        ),
        // Compact pill-shaped Message button
        Padding(
          padding: const EdgeInsets.only(bottom: 18),
          child: Material(
            color: _showQuickReplies
                ? c.buttonBg
                : (c.isDark ? kSurface : kLightSurface)
                    .withValues(alpha: c.isDark ? 0.78 : 0.92),
            shape: StadiumBorder(
              side: BorderSide(
                color: _showQuickReplies ? Colors.transparent : c.border,
              ),
            ),
            child: InkWell(
              customBorder: const StadiumBorder(),
              onTap: () {
                HapticFeedback.selectionClick();
                setState(() => _showQuickReplies = !_showQuickReplies);
              },
              child: Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: 14,
                  vertical: 7,
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Icon(
                      Icons.chat_bubble_rounded,
                      size: 13,
                      color: _showQuickReplies ? c.buttonFg : c.textPrimary,
                    ),
                    const SizedBox(width: 6),
                    Text(
                      'Message',
                      style: GoogleFonts.exo2(
                        color: _showQuickReplies ? c.buttonFg : c.textPrimary,
                        fontSize: 12.5,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
        // Split rounded-rectangle Decline & Accept bars
        Row(
          children: [
            Expanded(
              child: _ActionBarButton(
                icon: Icons.call_end_rounded,
                label: 'Decline',
                bgColor: _declineColor,
                height: 58,
                onTap: () {
                  HapticFeedback.mediumImpact();
                  setState(() => _showQuickReplies = false);
                  CallService.instance.declineIncomingCall();
                },
              ),
            ),
            const SizedBox(width: 12),
            Expanded(
              child: _ActionBarButton(
                icon: Icons.call_rounded,
                label: 'Accept',
                bgColor: _acceptColor,
                height: 58,
                onTap: () {
                  HapticFeedback.mediumImpact();
                  setState(() => _showQuickReplies = false);
                  CallService.instance.acceptIncomingCall();
                },
              ),
            ),
          ],
        ),
      ],
    );
  }

  Widget _buildActiveControls(CallSessionState state) {
    final c = AppThemeColors.of(context);
    final tileBg = (c.isDark ? kSurface : kLightSurface)
        .withValues(alpha: c.isDark ? 0.78 : 0.90);

    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        // Row of Aera-tinted rounded-rectangle action tiles
        Row(
          children: [
            Expanded(
              child: _ControlTile(
                icon: state.isMuted ? Icons.mic_off_rounded : Icons.mic_rounded,
                label: 'Mute',
                bgColor: state.isMuted ? c.buttonBg : tileBg,
                borderColor: state.isMuted ? Colors.transparent : c.border,
                fgColor: state.isMuted ? c.buttonFg : c.textPrimary,
                onTap: () {
                  HapticFeedback.selectionClick();
                  CallService.instance.toggleMute();
                },
              ),
            ),
            if (!kIsWeb) ...[
              const SizedBox(width: 10),
              Expanded(
                child: _ControlTile(
                  icon: state.isSpeakerOn
                      ? Icons.volume_up_rounded
                      : Icons.volume_down_rounded,
                  label: 'Speaker',
                  bgColor: state.isSpeakerOn ? c.buttonBg : tileBg,
                  borderColor:
                      state.isSpeakerOn ? Colors.transparent : c.border,
                  fgColor: state.isSpeakerOn ? c.buttonFg : c.textPrimary,
                  onTap: () {
                    HapticFeedback.selectionClick();
                    CallService.instance.toggleSpeaker();
                  },
                ),
              ),
            ],
            const SizedBox(width: 10),
            Expanded(
              child: _ControlTile(
                icon: state.isOnHold
                    ? Icons.play_arrow_rounded
                    : Icons.pause_rounded,
                label: state.isOnHold ? 'Resume' : 'Hold',
                bgColor: state.isOnHold ? _holdColor : tileBg,
                borderColor:
                    state.isOnHold ? Colors.transparent : c.border,
                fgColor: state.isOnHold
                    ? (c.isDark ? kBackground : Colors.white)
                    : c.textPrimary,
                onTap: () {
                  HapticFeedback.selectionClick();
                  CallService.instance.toggleHold();
                },
              ),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: _ControlTile(
                icon: Icons.chat_bubble_outline_rounded,
                label: 'Chat',
                bgColor: tileBg,
                borderColor: c.border,
                fgColor: c.textPrimary,
                onTap: () {
                  HapticFeedback.selectionClick();
                  CallService.instance.minimizeCall();
                },
              ),
            ),
          ],
        ),
        const SizedBox(height: 14),
        // Full-width rounded-rectangle End Call bar
        _ActionBarButton(
          icon: Icons.call_end_rounded,
          label: 'End call',
          bgColor: _declineColor,
          height: 54,
          onTap: () {
            HapticFeedback.mediumImpact();
            CallService.instance.endCall();
          },
        ),
      ],
    );
  }
}

class _BareIconButton extends StatelessWidget {
  final IconData icon;
  final double size;
  final double tapSize;
  final Color color;
  final VoidCallback onTap;

  const _BareIconButton({
    required this.icon,
    this.size = 24,
    this.tapSize = 44,
    this.color = Colors.white,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return Material(
      color: Colors.transparent,
      borderRadius: BorderRadius.circular(12),
      child: InkWell(
        borderRadius: BorderRadius.circular(12),
        onTap: onTap,
        child: SizedBox(
          width: tapSize,
          height: tapSize,
          child: Icon(icon, color: color, size: size),
        ),
      ),
    );
  }
}

class _ControlTile extends StatelessWidget {
  final IconData icon;
  final String label;
  final Color bgColor;
  final Color borderColor;
  final Color fgColor;
  final VoidCallback onTap;

  const _ControlTile({
    required this.icon,
    required this.label,
    required this.bgColor,
    required this.borderColor,
    required this.fgColor,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return Material(
      color: bgColor,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(16),
        side: BorderSide(color: borderColor, width: 1),
      ),
      child: InkWell(
        borderRadius: BorderRadius.circular(16),
        onTap: onTap,
        child: SizedBox(
          height: 64,
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              Icon(icon, color: fgColor, size: 22),
              const SizedBox(height: 5),
              Text(
                label,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: GoogleFonts.exo2(
                  color: fgColor.withValues(alpha: 0.92),
                  fontSize: 11.5,
                  fontWeight: FontWeight.w500,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _ActionBarButton extends StatelessWidget {
  final IconData icon;
  final String label;
  final Color bgColor;
  final double height;
  final VoidCallback onTap;

  const _ActionBarButton({
    required this.icon,
    required this.label,
    required this.bgColor,
    this.height = 56,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return Material(
      color: bgColor,
      borderRadius: BorderRadius.circular(16),
      child: InkWell(
        borderRadius: BorderRadius.circular(16),
        onTap: onTap,
        child: SizedBox(
          height: height,
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              Icon(icon, color: Colors.white, size: 22),
              const SizedBox(width: 9),
              Text(
                label,
                style: GoogleFonts.exo2(
                  color: Colors.white,
                  fontSize: 15,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
