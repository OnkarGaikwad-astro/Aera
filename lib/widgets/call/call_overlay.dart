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

class _CallOverlayState extends State<CallOverlay>
    with SingleTickerProviderStateMixin {
  late final AnimationController _pulseController;

  @override
  void initState() {
    super.initState();
    _pulseController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1400),
    )..repeat(reverse: true);
  }

  @override
  void dispose() {
    _pulseController.dispose();
    super.dispose();
  }

  String _formatDuration(int totalSeconds) {
    final m = (totalSeconds ~/ 60).toString().padLeft(2, '0');
    final s = (totalSeconds % 60).toString().padLeft(2, '0');
    return '$m:$s';
  }

  @override
  Widget build(BuildContext context) {
    return ValueListenableBuilder<CallSessionState>(
      valueListenable: CallService.instance.session,
      builder: (context, state, _) {
        if (!state.isActive) {
          return const SizedBox.shrink();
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

  Widget _buildMinimizedBanner(CallSessionState state) {
    final statusLabel = state.isOnHold
        ? 'On hold'
        : switch (state.status) {
            CallStatus.outgoingRinging => 'Ringing...',
            CallStatus.connecting => 'Connecting...',
            CallStatus.connected => _formatDuration(state.elapsedSeconds),
            _ => '',
          };

    return Positioned(
      top: 0,
      left: 0,
      right: 0,
      child: SafeArea(
        bottom: false,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(12, 8, 12, 0),
          child: Material(
            color: const Color(0xFF10203F),
            elevation: 10,
            borderRadius: BorderRadius.circular(18),
            child: InkWell(
              borderRadius: BorderRadius.circular(18),
              onTap: () => CallService.instance.expandCall(),
              child: Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: 12,
                  vertical: 9,
                ),
                child: Row(
                  children: [
                    UserAvatar(
                      imageUrl: state.avatarUrl,
                      size: 38,
                      borderRadius: 12,
                    ),
                    const SizedBox(width: 10),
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
                              color: Colors.white,
                              fontSize: 14.5,
                              fontWeight: FontWeight.w600,
                            ),
                          ),
                          Row(
                            children: [
                              Container(
                                width: 6,
                                height: 6,
                                decoration: BoxDecoration(
                                  shape: BoxShape.circle,
                                  color: state.isOnHold
                                      ? const Color(0xFFFBBF24)
                                      : const Color(0xFF4ADE80),
                                ),
                              ),
                              const SizedBox(width: 5),
                              Text(
                                statusLabel,
                                style: GoogleFonts.exo2(
                                  color: state.isOnHold
                                      ? const Color(0xFFFBBF24)
                                      : const Color(0xFF4ADE80),
                                  fontSize: 12,
                                  fontWeight: FontWeight.w600,
                                ),
                              ),
                            ],
                          ),
                        ],
                      ),
                    ),
                    IconButton(
                      onPressed: () {
                        HapticFeedback.selectionClick();
                        CallService.instance.toggleMute();
                      },
                      icon: Icon(
                        state.isMuted
                            ? Icons.mic_off_rounded
                            : Icons.mic_rounded,
                        color: state.isMuted ? kAccent : Colors.white,
                        size: 20,
                      ),
                    ),
                    IconButton(
                      onPressed: () {
                        HapticFeedback.mediumImpact();
                        CallService.instance.endCall();
                      },
                      style: IconButton.styleFrom(
                        backgroundColor: const Color(0xFFE53935),
                      ),
                      icon: const Icon(
                        Icons.call_end_rounded,
                        color: Colors.white,
                        size: 18,
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildFullScreenCall(CallSessionState state) {
    final isIncoming = state.status == CallStatus.incomingRinging;
    final isConnected = state.status == CallStatus.connected;
    final accentColor = state.isOnHold
        ? const Color(0xFFFBBF24)
        : (isConnected ? const Color(0xFF4ADE80) : kAccent);

    final subtitle = state.isOnHold
        ? 'Call on hold'
        : switch (state.status) {
            CallStatus.incomingRinging =>
              state.isGroup ? 'Incoming group call' : 'Incoming voice call',
            CallStatus.outgoingRinging => 'Ringing...',
            CallStatus.connecting => 'Connecting...',
            CallStatus.connected => _formatDuration(state.elapsedSeconds),
            CallStatus.idle => '',
          };

    return Positioned.fill(
      child: Material(
        color: const Color(0xFF070C18),
        child: Stack(
          fit: StackFit.expand,
          children: [
            // Soft blurred backdrop matching the caller/group avatar
            if (state.avatarUrl.startsWith('http'))
              ImageFiltered(
                imageFilter: ImageFilter.blur(sigmaX: 52, sigmaY: 52),
                child: Opacity(
                  opacity: 0.34,
                  child: CachedNetworkImage(
                    imageUrl: state.avatarUrl,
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
                  colors: [
                    const Color(0xFF0B1426).withValues(alpha: 0.72),
                    const Color(0xFF070B16).withValues(alpha: 0.90),
                  ],
                ),
              ),
            ),
            SafeArea(
              child: Column(
                children: [
                  // Top bar
                  Padding(
                    padding: const EdgeInsets.fromLTRB(12, 8, 12, 0),
                    child: Row(
                      children: [
                        if (!isIncoming)
                          _TopGlassIcon(
                            icon: Icons.keyboard_arrow_down_rounded,
                            onTap: () => CallService.instance.minimizeCall(),
                          )
                        else
                          const SizedBox(width: 42),
                        Expanded(
                          child: Center(
                            child: Container(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 12,
                                vertical: 5,
                              ),
                              decoration: BoxDecoration(
                                color: Colors.white.withValues(alpha: 0.08),
                                borderRadius: BorderRadius.circular(20),
                              ),
                              child: Row(
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  Icon(
                                    state.isGroup
                                        ? Icons.groups_rounded
                                        : Icons.lock_outline_rounded,
                                    size: 13,
                                    color: Colors.white70,
                                  ),
                                  const SizedBox(width: 5),
                                  Text(
                                    state.isGroup
                                        ? 'Group Voice'
                                        : 'Aera Voice',
                                    style: GoogleFonts.exo2(
                                      color: Colors.white70,
                                      fontSize: 12,
                                      fontWeight: FontWeight.w500,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          ),
                        ),
                        if (!isIncoming)
                          _TopGlassIcon(
                            icon: Icons.chat_bubble_outline_rounded,
                            iconSize: 19,
                            onTap: () => CallService.instance.minimizeCall(),
                          )
                        else
                          const SizedBox(width: 42),
                      ],
                    ),
                  ),

                  const Spacer(flex: 2),

                  // Avatar with subtle pulsing ring
                  AnimatedBuilder(
                    animation: _pulseController,
                    builder: (_, child) {
                      final activePulse = isConnected && !state.isOnHold
                          ? _pulseController.value * 4
                          : _pulseController.value * 11;
                      return Container(
                        padding: EdgeInsets.all(6 + activePulse),
                        decoration: BoxDecoration(
                          borderRadius: BorderRadius.circular(46),
                          border: Border.all(
                            color: accentColor.withValues(
                              alpha: isConnected ? 0.42 : 0.32,
                            ),
                            width: 1.8,
                          ),
                        ),
                        child: child,
                      );
                    },
                    child: UserAvatar(
                      imageUrl: state.avatarUrl,
                      size: 132,
                      borderRadius: 38,
                    ),
                  ),

                  const SizedBox(height: 24),

                  // Name
                  Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 28),
                    child: Text(
                      state.title,
                      textAlign: TextAlign.center,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.josefinSans(
                        color: Colors.white,
                        fontSize: 28,
                        fontWeight: FontWeight.w600,
                        letterSpacing: 0.2,
                      ),
                    ),
                  ),

                  const SizedBox(height: 10),

                  // Status / Timer pill
                  Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 14,
                      vertical: 5,
                    ),
                    decoration: BoxDecoration(
                      color: accentColor.withValues(alpha: 0.14),
                      borderRadius: BorderRadius.circular(20),
                    ),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Container(
                          width: 7,
                          height: 7,
                          decoration: BoxDecoration(
                            color: accentColor,
                            shape: BoxShape.circle,
                          ),
                        ),
                        const SizedBox(width: 7),
                        Text(
                          subtitle,
                          style: GoogleFonts.exo2(
                            color: accentColor,
                            fontSize: 13.5,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                      ],
                    ),
                  ),

                  if (state.isMuted && !isIncoming) ...[
                    const SizedBox(height: 10),
                    Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        const Icon(
                          Icons.mic_off_rounded,
                          size: 14,
                          color: Colors.white60,
                        ),
                        const SizedBox(width: 5),
                        Text(
                          'Microphone muted',
                          style: GoogleFonts.exo2(
                            color: Colors.white60,
                            fontSize: 12,
                          ),
                        ),
                      ],
                    ),
                  ],

                  if (state.status != CallStatus.connected &&
                      state.status != CallStatus.incomingRinging &&
                      state.debugStatus.isNotEmpty) ...[
                    const SizedBox(height: 8),
                    Text(
                      state.debugStatus,
                      textAlign: TextAlign.center,
                      style: GoogleFonts.exo2(
                        color: Colors.white38,
                        fontSize: 11,
                      ),
                    ),
                  ],

                  if (state.isGroup && state.participants.isNotEmpty) ...[
                    const SizedBox(height: 22),
                    Wrap(
                      spacing: 8,
                      runSpacing: 8,
                      alignment: WrapAlignment.center,
                      children: state.participants
                          .map(
                            (p) => Container(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 10,
                                vertical: 5,
                              ),
                              decoration: BoxDecoration(
                                color: Colors.white.withValues(alpha: 0.08),
                                borderRadius: BorderRadius.circular(20),
                              ),
                              child: Row(
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  UserAvatar(
                                    imageUrl: p.avatarUrl,
                                    size: 20,
                                    borderRadius: 7,
                                  ),
                                  const SizedBox(width: 6),
                                  Text(
                                    p.name,
                                    style: GoogleFonts.josefinSans(
                                      color: Colors.white,
                                      fontSize: 12.5,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          )
                          .toList(),
                    ),
                  ],

                  const Spacer(flex: 3),

                  // Bottom controls
                  Padding(
                    padding: const EdgeInsets.fromLTRB(20, 0, 20, 28),
                    child: isIncoming
                        ? Row(
                            mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                            children: [
                              _CallActionButton(
                                icon: Icons.call_end_rounded,
                                label: 'Decline',
                                size: 68,
                                bgColor: const Color(0xFFE53935),
                                onTap: () {
                                  HapticFeedback.mediumImpact();
                                  CallService.instance.declineIncomingCall();
                                },
                              ),
                              _CallActionButton(
                                icon: Icons.call_rounded,
                                label: 'Accept',
                                size: 68,
                                bgColor: const Color(0xFF22C55E),
                                onTap: () {
                                  HapticFeedback.mediumImpact();
                                  CallService.instance.acceptIncomingCall();
                                },
                              ),
                            ],
                          )
                        : Container(
                            padding: const EdgeInsets.fromLTRB(12, 18, 12, 16),
                            decoration: BoxDecoration(
                              color: Colors.white.withValues(alpha: 0.07),
                              borderRadius: BorderRadius.circular(28),
                              border: Border.all(
                                color: Colors.white.withValues(alpha: 0.08),
                              ),
                            ),
                            child: Column(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                Row(
                                  mainAxisAlignment:
                                      MainAxisAlignment.spaceEvenly,
                                  children: [
                                    _CallActionButton(
                                      icon: state.isMuted
                                          ? Icons.mic_off_rounded
                                          : Icons.mic_rounded,
                                      label: state.isMuted ? 'Unmute' : 'Mute',
                                      bgColor: state.isMuted
                                          ? Colors.white
                                          : Colors.white.withValues(alpha: 0.13),
                                      iconColor: state.isMuted
                                          ? Colors.black
                                          : Colors.white,
                                      onTap: () {
                                        HapticFeedback.selectionClick();
                                        CallService.instance.toggleMute();
                                      },
                                    ),
                                    if (!kIsWeb)
                                      _CallActionButton(
                                        icon: state.isSpeakerOn
                                            ? Icons.volume_up_rounded
                                            : Icons.hearing_rounded,
                                        label: state.isSpeakerOn
                                            ? 'Speaker'
                                            : 'Earpiece',
                                        bgColor: state.isSpeakerOn
                                            ? Colors.white
                                            : Colors.white
                                                .withValues(alpha: 0.13),
                                        iconColor: state.isSpeakerOn
                                            ? Colors.black
                                            : Colors.white,
                                        onTap: () {
                                          HapticFeedback.selectionClick();
                                          CallService.instance.toggleSpeaker();
                                        },
                                      ),
                                    _CallActionButton(
                                      icon: state.isOnHold
                                          ? Icons.play_arrow_rounded
                                          : Icons.pause_rounded,
                                      label: state.isOnHold ? 'Resume' : 'Hold',
                                      bgColor: state.isOnHold
                                          ? const Color(0xFFFBBF24)
                                          : Colors.white.withValues(alpha: 0.13),
                                      iconColor: state.isOnHold
                                          ? Colors.black
                                          : Colors.white,
                                      onTap: () {
                                        HapticFeedback.selectionClick();
                                        CallService.instance.toggleHold();
                                      },
                                    ),
                                    _CallActionButton(
                                      icon: Icons.chat_bubble_outline_rounded,
                                      label: 'Chat',
                                      bgColor:
                                          Colors.white.withValues(alpha: 0.13),
                                      onTap: () {
                                        HapticFeedback.selectionClick();
                                        CallService.instance.minimizeCall();
                                      },
                                    ),
                                  ],
                                ),
                                const SizedBox(height: 18),
                                Material(
                                  color: const Color(0xFFE53935),
                                  shape: const CircleBorder(),
                                  elevation: 6,
                                  shadowColor: const Color(0xFFE53935)
                                      .withValues(alpha: 0.45),
                                  child: InkWell(
                                    customBorder: const CircleBorder(),
                                    onTap: () {
                                      HapticFeedback.mediumImpact();
                                      CallService.instance.endCall();
                                    },
                                    child: const SizedBox(
                                      width: 66,
                                      height: 66,
                                      child: Icon(
                                        Icons.call_end_rounded,
                                        color: Colors.white,
                                        size: 30,
                                      ),
                                    ),
                                  ),
                                ),
                              ],
                            ),
                          ),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _TopGlassIcon extends StatelessWidget {
  final IconData icon;
  final double iconSize;
  final VoidCallback onTap;

  const _TopGlassIcon({
    required this.icon,
    this.iconSize = 24,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return Material(
      color: Colors.white.withValues(alpha: 0.09),
      shape: const CircleBorder(),
      child: InkWell(
        customBorder: const CircleBorder(),
        onTap: onTap,
        child: SizedBox(
          width: 42,
          height: 42,
          child: Icon(icon, color: Colors.white, size: iconSize),
        ),
      ),
    );
  }
}

class _CallActionButton extends StatelessWidget {
  final IconData icon;
  final String label;
  final Color bgColor;
  final Color iconColor;
  final double size;
  final VoidCallback onTap;

  const _CallActionButton({
    required this.icon,
    required this.label,
    required this.bgColor,
    this.iconColor = Colors.white,
    this.size = 56,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        Material(
          color: bgColor,
          shape: const CircleBorder(),
          child: InkWell(
            customBorder: const CircleBorder(),
            onTap: onTap,
            child: SizedBox(
              width: size,
              height: size,
              child: Icon(icon, color: iconColor, size: size * 0.44),
            ),
          ),
        ),
        const SizedBox(height: 7),
        Text(
          label,
          style: GoogleFonts.josefinSans(
            color: Colors.white70,
            fontSize: 12,
          ),
        ),
      ],
    );
  }
}
