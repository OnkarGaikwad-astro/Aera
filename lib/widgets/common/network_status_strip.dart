import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/sync_queue_service.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

class NetworkStatusStrip extends StatelessWidget {
  const NetworkStatusStrip({super.key});

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    return ValueListenableBuilder<int>(
      valueListenable: SyncQueueService.instance.pendingCountNotifier,
      builder: (_, pending, _) {
        return ValueListenableBuilder<bool>(
          valueListenable: SyncQueueService.instance.isSyncingNotifier,
          builder: (_, syncing, _) {
            final show = pending > 0 || syncing;
            return AnimatedSize(
              duration: const Duration(milliseconds: 220),
              curve: Curves.easeOutCubic,
              child: show
                  ? Container(
                      width: double.infinity,
                      padding: const EdgeInsets.symmetric(
                        horizontal: 14,
                        vertical: 6,
                      ),
                      decoration: BoxDecoration(
                        color: c.isDark
                            ? (c.isAmoled
                                ? const Color(0xFF0E0E0E)
                                : const Color(0xFF15223C).withValues(alpha: 0.94))
                            : const Color(0xFF5E4B3C).withValues(alpha: 0.96),
                        border: Border(
                          bottom: BorderSide(color: c.divider, width: 0.6),
                        ),
                      ),
                      child: Row(
                        children: [
                          if (syncing)
                            const SizedBox(
                              width: 12,
                              height: 12,
                              child: CircularProgressIndicator(
                                strokeWidth: 1.8,
                                color: kAccent,
                              ),
                            )
                          else
                            const Icon(
                              Icons.cloud_off_rounded,
                              size: 13.5,
                              color: Color(0xFFF5B971),
                            ),
                          const SizedBox(width: 8),
                          Expanded(
                            child: Text(
                              syncing
                                  ? (pending > 0
                                      ? 'Syncing $pending queued message${pending == 1 ? '' : 's'}…'
                                      : 'Syncing messages…')
                                  : 'Offline • $pending queued message${pending == 1 ? '' : 's'}',
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: GoogleFonts.spaceGrotesk(
                                fontSize: 11.5,
                                color: Colors.white.withValues(alpha: 0.92),
                                fontWeight: FontWeight.w500,
                              ),
                            ),
                          ),
                          if (!syncing && pending > 0)
                            GestureDetector(
                              onTap: () {
                                HapticFeedback.selectionClick();
                                SyncQueueService.instance.flushQueue();
                              },
                              child: Padding(
                                padding:
                                    const EdgeInsets.symmetric(horizontal: 4),
                                child: Text(
                                  'Retry',
                                  style: GoogleFonts.spaceGrotesk(
                                    fontSize: 11.5,
                                    color: kAccent,
                                    fontWeight: FontWeight.w600,
                                  ),
                                ),
                              ),
                            ),
                        ],
                      ),
                    )
                  : const SizedBox.shrink(),
            );
          },
        );
      },
    );
  }
}
