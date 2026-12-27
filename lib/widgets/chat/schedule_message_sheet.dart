import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/scheduled_message_service.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

Future<void> showScheduleMessageSheet(
  BuildContext context, {
  required String messageText,
  required ValueChanged<DateTime> onSchedule,
}) {
  final c = AppThemeColors.of(context);
  final now = DateTime.now();
  final tonight = DateTime(now.year, now.month, now.day, 21, 0);
  final tomorrowMorning = DateTime(now.year, now.month, now.day + 1, 8, 0);

  final options = <({String label, String subtitle, DateTime when})>[
    (
      label: 'In 10 seconds (Debug)',
      subtitle: 'Quick test',
      when: now.add(const Duration(seconds: 10)),
    ),
    (
      label: 'In 1 minute',
      subtitle: ScheduledMessageService.formatWhen(
        now.add(const Duration(minutes: 1)).millisecondsSinceEpoch,
      ),
      when: now.add(const Duration(minutes: 1)),
    ),
    (
      label: 'In 10 minutes',
      subtitle: ScheduledMessageService.formatWhen(
        now.add(const Duration(minutes: 10)).millisecondsSinceEpoch,
      ),
      when: now.add(const Duration(minutes: 10)),
    ),
    (
      label: 'In 1 hour',
      subtitle: ScheduledMessageService.formatWhen(
        now.add(const Duration(hours: 1)).millisecondsSinceEpoch,
      ),
      when: now.add(const Duration(hours: 1)),
    ),
    if (tonight.isAfter(now.add(const Duration(minutes: 5))))
      (
        label: 'Tonight (9:00 PM)',
        subtitle: 'Today 21:00',
        when: tonight,
      ),
    (
      label: 'Tomorrow morning',
      subtitle: 'Tomorrow 08:00',
      when: tomorrowMorning,
    ),
  ];

  return showModalBottomSheet<void>(
    context: context,
    backgroundColor: c.surface,
    shape: const RoundedRectangleBorder(
      borderRadius: BorderRadius.vertical(top: Radius.circular(22)),
    ),
    builder: (ctx) => SafeArea(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          const SizedBox(height: 10),
          Container(
            width: 38,
            height: 4,
            decoration: BoxDecoration(
              color: c.border,
              borderRadius: BorderRadius.circular(2),
            ),
          ),
          Padding(
            padding: const EdgeInsets.fromLTRB(20, 14, 20, 2),
            child: Align(
              alignment: Alignment.centerLeft,
              child: Text(
                'Schedule Message',
                style: GoogleFonts.josefinSans(
                  fontSize: 18,
                  fontWeight: FontWeight.w600,
                  color: c.textPrimary,
                ),
              ),
            ),
          ),
          Padding(
            padding: const EdgeInsets.fromLTRB(20, 0, 20, 10),
            child: Align(
              alignment: Alignment.centerLeft,
              child: Text(
                '"$messageText"',
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: GoogleFonts.exo2(
                  fontSize: 12.5,
                  color: c.textSecondary,
                ),
              ),
            ),
          ),
          ...options.map(
            (opt) => ListTile(
              contentPadding: const EdgeInsets.symmetric(horizontal: 20),
              leading: const Icon(
                Icons.schedule_send_rounded,
                color: kAccent,
                size: 20,
              ),
              title: Text(
                opt.label,
                style: GoogleFonts.josefinSans(
                  color: c.textPrimary,
                  fontWeight: FontWeight.w500,
                ),
              ),
              subtitle: Text(
                opt.subtitle,
                style: GoogleFonts.exo2(
                  color: c.textSecondary,
                  fontSize: 12,
                ),
              ),
              onTap: () {
                HapticFeedback.selectionClick();
                Navigator.pop(ctx);
                onSchedule(opt.when);
              },
            ),
          ),
          ListTile(
            contentPadding: const EdgeInsets.symmetric(horizontal: 20),
            leading: Icon(
              Icons.calendar_today_rounded,
              color: c.textPrimary,
              size: 19,
            ),
            title: Text(
              'Pick date & time',
              style: GoogleFonts.josefinSans(
                color: c.textPrimary,
                fontWeight: FontWeight.w500,
              ),
            ),
            onTap: () async {
              Navigator.pop(ctx);
              final pickedDate = await showDatePicker(
                context: context,
                initialDate: now,
                firstDate: now,
                lastDate: now.add(const Duration(days: 365)),
              );
              if (pickedDate == null || !context.mounted) return;
              final pickedTime = await showTimePicker(
                context: context,
                initialTime: TimeOfDay.fromDateTime(
                  now.add(const Duration(minutes: 15)),
                ),
              );
              if (pickedTime == null) return;
              final scheduled = DateTime(
                pickedDate.year,
                pickedDate.month,
                pickedDate.day,
                pickedTime.hour,
                pickedTime.minute,
              );
              if (scheduled.isAfter(DateTime.now())) {
                onSchedule(scheduled);
              }
            },
          ),
          const SizedBox(height: 10),
        ],
      ),
    ),
  );
}

Future<void> showScheduledMessagesListSheet(
  BuildContext context, {
  required String chatId,
}) {
  final c = AppThemeColors.of(context);
  return showModalBottomSheet<void>(
    context: context,
    backgroundColor: c.surface,
    shape: const RoundedRectangleBorder(
      borderRadius: BorderRadius.vertical(top: Radius.circular(22)),
    ),
    builder: (ctx) => SafeArea(
      child: ValueListenableBuilder<List<Map<String, dynamic>>>(
        valueListenable: ScheduledMessageService.instance.items,
        builder: (_, _, _) {
          final list = ScheduledMessageService.instance.forChat(chatId);
          return Padding(
            padding: const EdgeInsets.fromLTRB(16, 12, 16, 16),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Center(
                  child: Container(
                    width: 38,
                    height: 4,
                    decoration: BoxDecoration(
                      color: c.border,
                      borderRadius: BorderRadius.circular(2),
                    ),
                  ),
                ),
                const SizedBox(height: 14),
                Text(
                  'Scheduled Messages (${list.length})',
                  style: GoogleFonts.josefinSans(
                    fontSize: 17,
                    fontWeight: FontWeight.w600,
                    color: c.textPrimary,
                  ),
                ),
                const SizedBox(height: 10),
                if (list.isEmpty)
                  Padding(
                    padding: const EdgeInsets.symmetric(vertical: 18),
                    child: Center(
                      child: Text(
                        'No scheduled messages for this chat.',
                        style: GoogleFonts.exo2(color: c.textSecondary),
                      ),
                    ),
                  )
                else
                  ...list.map((m) {
                    final id = m['id']?.toString() ?? '';
                    final msg = m['msg']?.toString() ?? '';
                    final whenMs =
                        (m['scheduled_at_ms'] as num?)?.toInt() ?? 0;
                    return ListTile(
                      contentPadding: EdgeInsets.zero,
                      title: Text(
                        msg,
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                        style: GoogleFonts.exo2(
                          color: c.textPrimary,
                          fontSize: 14,
                        ),
                      ),
                      subtitle: Text(
                        ScheduledMessageService.formatWhen(whenMs),
                        style: GoogleFonts.exo2(
                          color: kAccent,
                          fontSize: 12,
                        ),
                      ),
                      trailing: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          IconButton(
                            tooltip: 'Send now',
                            onPressed: () {
                              HapticFeedback.selectionClick();
                              ScheduledMessageService.instance.sendNow(id);
                            },
                            icon: const Icon(
                              Icons.send_rounded,
                              size: 18,
                              color: kAccent,
                            ),
                          ),
                          IconButton(
                            tooltip: 'Cancel',
                            onPressed: () {
                              HapticFeedback.selectionClick();
                              ScheduledMessageService.instance
                                  .cancelScheduled(id);
                            },
                            icon: const Icon(
                              Icons.close_rounded,
                              size: 19,
                              color: Color(0xFFD14343),
                            ),
                          ),
                        ],
                      ),
                    );
                  }),
              ],
            ),
          );
        },
      ),
    ),
  );
}

class ScheduledMessagesInChat extends StatelessWidget {
  final String chatId;

  const ScheduledMessagesInChat({super.key, required this.chatId});

  @override
  Widget build(BuildContext context) {
    return ValueListenableBuilder<List<Map<String, dynamic>>>(
      valueListenable: ScheduledMessageService.instance.items,
      builder: (_, _, _) {
        final list = ScheduledMessageService.instance.forChat(chatId);
        if (list.isEmpty) return const SizedBox.shrink();

        return SizedBox(
          width: double.infinity,
          child: Padding(
            padding: const EdgeInsets.fromLTRB(12, 4, 12, 6),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: list.map((m) {
                final msg = m['msg']?.toString() ?? '';
                final whenMs = (m['scheduled_at_ms'] as num?)?.toInt() ?? 0;
                final createdMs = (m['created_at_ms'] as num?)?.toInt() ?? 0;
                final c = AppThemeColors.of(context);
                final accent = c.isDark ? kAccent : kLightAppBar;
                final nowMs = DateTime.now().millisecondsSinceEpoch;
                final totalMs =
                    (whenMs - createdMs).clamp(1000, 86400 * 30 * 1000);
                final startProgress = createdMs > 0
                    ? ((nowMs - createdMs) / totalMs).clamp(0.0, 1.0)
                    : 0.0;
                final remainingMs = (whenMs - nowMs).clamp(0, totalMs);

                return Padding(
                  padding: const EdgeInsets.only(top: 6),
                  child: GestureDetector(
                    onTap: () => showScheduledMessagesListSheet(
                      context,
                      chatId: chatId,
                    ),
                    child: ConstrainedBox(
                      constraints: BoxConstraints(
                        maxWidth: MediaQuery.sizeOf(context).width * 0.78,
                      ),
                      child: Opacity(
                        opacity: 0.90,
                        child: ClipRRect(
                          borderRadius: const BorderRadius.only(
                            topLeft: Radius.circular(14),
                            topRight: Radius.circular(14),
                            bottomLeft: Radius.circular(4),
                            bottomRight: Radius.circular(14),
                          ),
                          child: Container(
                            color: c.sentBubble,
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                Padding(
                                  padding:
                                      const EdgeInsets.fromLTRB(13, 9, 12, 9),
                                  child: Row(
                                    mainAxisSize: MainAxisSize.min,
                                    crossAxisAlignment:
                                        CrossAxisAlignment.center,
                                    children: [
                                      SizedBox(
                                        width: 24,
                                        height: 24,
                                        child: Stack(
                                          alignment: Alignment.center,
                                          children: [
                                            TweenAnimationBuilder<double>(
                                              key: ValueKey(
                                                'sched_ring_${m['id']}',
                                              ),
                                              tween: Tween<double>(
                                                begin: startProgress,
                                                end: 1.0,
                                              ),
                                              duration: Duration(
                                                milliseconds: remainingMs,
                                              ),
                                              builder: (_, value, _) =>
                                                  CircularProgressIndicator(
                                                value: remainingMs <= 0
                                                    ? null
                                                    : value,
                                                strokeWidth: 2.4,
                                                strokeCap: StrokeCap.round,
                                                backgroundColor: accent
                                                    .withValues(alpha: 0.22),
                                                valueColor:
                                                    AlwaysStoppedAnimation<
                                                        Color>(accent),
                                              ),
                                            ),
                                            Icon(
                                              Icons.schedule_rounded,
                                              size: 11.5,
                                              color: accent,
                                            ),
                                          ],
                                        ),
                                      ),
                                      const SizedBox(width: 10),
                                      Flexible(
                                        child: Column(
                                          crossAxisAlignment:
                                              CrossAxisAlignment.start,
                                          mainAxisSize: MainAxisSize.min,
                                          children: [
                                            Text(
                                              msg,
                                              style: GoogleFonts.josefinSans(
                                                color: c.isAmoled
                                                    ? kAmoledTextPrimary
                                                    : Colors.black,
                                                fontSize: 15,
                                                fontWeight: FontWeight.w500,
                                              ),
                                            ),
                                            const SizedBox(height: 1),
                                            Text(
                                              remainingMs <= 0
                                                  ? 'Sending…'
                                                  : 'Scheduled • ${ScheduledMessageService.formatClockTime(whenMs)}',
                                              style: GoogleFonts.spaceGrotesk(
                                                color: c.isAmoled
                                                    ? kAmoledTextSecondary
                                                    : Colors.black54,
                                                fontSize: 10.5,
                                                fontWeight: FontWeight.w600,
                                              ),
                                            ),
                                          ],
                                        ),
                                      ),
                                    ],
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
              }).toList(),
            ),
          ),
        );
      },
    );
  }
}
