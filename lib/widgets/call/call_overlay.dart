import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/call_service.dart';
import 'package:aera/widgets/user_avatar.dart';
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
  bool _minimized = false;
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
          if (_minimized) _minimized = false;
          return const SizedBox.shrink();
        }

        final renderers = CallService.instance.activeRemoteRenderers;

        return Stack(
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
            if (_minimized && state.status != CallStatus.incomingRinging)
              _buildMinimizedBanner(state)
            else
              _buildFullScreenCall(state),
          ],
        );
      },
    );
  }

  Widget _buildMinimizedBanner(CallSessionState state) {
    final statusLabel = switch (state.status) {
      CallStatus.outgoingRinging => 'Calling...',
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
            elevation: 8,
            borderRadius: BorderRadius.circular(16),
            child: InkWell(
              borderRadius: BorderRadius.circular(16),
              onTap: () => setState(() => _minimized = false),
              child: Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: 12,
                  vertical: 9,
                ),
                child: Row(
                  children: [
                    UserAvatar(
                      imageUrl: state.avatarUrl,
                      size: 36,
                      borderRadius: 11,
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
                              fontSize: 14,
                              fontWeight: FontWeight.w600,
                            ),
                          ),
                          Text(
                            statusLabel,
                            style: GoogleFonts.exo2(
                              color: const Color(0xFF4ADE80),
                              fontSize: 12,
                              fontWeight: FontWeight.w600,
                            ),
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
    final subtitle = switch (state.status) {
      CallStatus.incomingRinging =>
        state.isGroup ? 'Incoming group voice call' : 'Incoming voice call',
      CallStatus.outgoingRinging => 'Ringing...',
      CallStatus.connecting => 'Connecting...',
      CallStatus.connected => _formatDuration(state.elapsedSeconds),
      CallStatus.idle => '',
    };

    return Positioned.fill(
      child: Material(
        color: const Color(0xFF0A1120),
        child: Container(
          decoration: const BoxDecoration(
            gradient: LinearGradient(
              begin: Alignment.topCenter,
              end: Alignment.bottomCenter,
              colors: [Color(0xFF0F1C36), Color(0xFF080D1A)],
            ),
          ),
          child: SafeArea(
            child: Column(
              children: [
                Padding(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 12,
                    vertical: 8,
                  ),
                  child: Row(
                    children: [
                      if (!isIncoming)
                        IconButton(
                          tooltip: 'Minimize',
                          onPressed: () => setState(() => _minimized = true),
                          icon: const Icon(
                            Icons.keyboard_arrow_down_rounded,
                            color: Colors.white70,
                            size: 28,
                          ),
                        )
                      else
                        const SizedBox(width: 48),
                      Expanded(
                        child: Text(
                          state.isGroup
                              ? 'Aera Group Voice'
                              : 'Aera Voice Call',
                          textAlign: TextAlign.center,
                          style: GoogleFonts.exo2(
                            color: Colors.white60,
                            fontSize: 13,
                            fontWeight: FontWeight.w500,
                            letterSpacing: 0.5,
                          ),
                        ),
                      ),
                      const SizedBox(width: 48),
                    ],
                  ),
                ),
                const Spacer(flex: 2),
                AnimatedBuilder(
                  animation: _pulseController,
                  builder: (_, child) {
                    final ring = state.status == CallStatus.connected
                        ? 0.0
                        : _pulseController.value * 10;
                    return Container(
                      padding: EdgeInsets.all(6 + ring),
                      decoration: BoxDecoration(
                        borderRadius: BorderRadius.circular(42),
                        border: Border.all(
                          color: (state.status == CallStatus.connected
                                  ? const Color(0xFF4ADE80)
                                  : kAccent)
                              .withValues(alpha: 0.35),
                          width: 2,
                        ),
                      ),
                      child: child,
                    );
                  },
                  child: UserAvatar(
                    imageUrl: state.avatarUrl,
                    size: 112,
                    borderRadius: 34,
                  ),
                ),
                const SizedBox(height: 22),
                Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 24),
                  child: Text(
                    state.title,
                    textAlign: TextAlign.center,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: GoogleFonts.josefinSans(
                      color: Colors.white,
                      fontSize: 26,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
                const SizedBox(height: 8),
                Text(
                  subtitle,
                  style: GoogleFonts.exo2(
                    color: state.status == CallStatus.connected
                        ? const Color(0xFF4ADE80)
                        : Colors.white70,
                    fontSize: 15,
                    fontWeight: FontWeight.w600,
                  ),
                ),
                if (state.isGroup && state.participants.isNotEmpty) ...[
                  const SizedBox(height: 24),
                  Wrap(
                    spacing: 10,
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
                Padding(
                  padding: const EdgeInsets.fromLTRB(28, 0, 28, 36),
                  child: isIncoming
                      ? Row(
                          mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                          children: [
                            _CallActionButton(
                              icon: Icons.call_end_rounded,
                              label: 'Decline',
                              bgColor: const Color(0xFFE53935),
                              onTap: () {
                                HapticFeedback.mediumImpact();
                                CallService.instance.declineIncomingCall();
                              },
                            ),
                            _CallActionButton(
                              icon: Icons.call_rounded,
                              label: 'Accept',
                              bgColor: const Color(0xFF22C55E),
                              onTap: () {
                                HapticFeedback.mediumImpact();
                                CallService.instance.acceptIncomingCall();
                              },
                            ),
                          ],
                        )
                      : Row(
                          mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                          children: [
                            _CallActionButton(
                              icon: state.isMuted
                                  ? Icons.mic_off_rounded
                                  : Icons.mic_rounded,
                              label: state.isMuted ? 'Unmute' : 'Mute',
                              bgColor: state.isMuted
                                  ? Colors.white
                                  : Colors.white.withValues(alpha: 0.14),
                              iconColor:
                                  state.isMuted ? Colors.black : Colors.white,
                              onTap: () {
                                HapticFeedback.selectionClick();
                                CallService.instance.toggleMute();
                              },
                            ),
                            _CallActionButton(
                              icon: Icons.call_end_rounded,
                              label: 'End',
                              bgColor: const Color(0xFFE53935),
                              onTap: () {
                                HapticFeedback.mediumImpact();
                                CallService.instance.endCall();
                              },
                            ),
                            if (!kIsWeb)
                              _CallActionButton(
                                icon: state.isSpeakerOn
                                    ? Icons.volume_up_rounded
                                    : Icons.hearing_rounded,
                                label: 'Speaker',
                                bgColor: state.isSpeakerOn
                                    ? Colors.white
                                    : Colors.white.withValues(alpha: 0.14),
                                iconColor: state.isSpeakerOn
                                    ? Colors.black
                                    : Colors.white,
                                onTap: () {
                                  HapticFeedback.selectionClick();
                                  CallService.instance.toggleSpeaker();
                                },
                              ),
                          ],
                        ),
                ),
              ],
            ),
          ),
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
  final VoidCallback onTap;

  const _CallActionButton({
    required this.icon,
    required this.label,
    required this.bgColor,
    this.iconColor = Colors.white,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        InkWell(
          borderRadius: BorderRadius.circular(32),
          onTap: onTap,
          child: Container(
            width: 62,
            height: 62,
            decoration: BoxDecoration(
              color: bgColor,
              shape: BoxShape.circle,
            ),
            child: Icon(icon, color: iconColor, size: 28),
          ),
        ),
        const SizedBox(height: 8),
        Text(
          label,
          style: GoogleFonts.josefinSans(
            color: Colors.white70,
            fontSize: 12.5,
          ),
        ),
      ],
    );
  }
}
