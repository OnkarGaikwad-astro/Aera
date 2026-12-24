import 'dart:async';

import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/sync_queue_service.dart';
import 'package:flutter/foundation.dart';
import 'package:hive_flutter/hive_flutter.dart';

class ScheduledMessageService {
  ScheduledMessageService._();
  static final ScheduledMessageService instance = ScheduledMessageService._();

  static const _hiveKey = 'scheduledMessages';

  final ValueNotifier<List<Map<String, dynamic>>> items =
      ValueNotifier<List<Map<String, dynamic>>>([]);
  Timer? _timer;
  bool _isDispatching = false;

  void loadFromCache() {
    if (!Hive.isBoxOpen(AppConstants.hiveBoxTheme)) return;
    final raw = Hive.box(AppConstants.hiveBoxTheme).get(_hiveKey);
    if (raw is List) {
      items.value = raw
          .whereType<Map>()
          .map((e) => Map<String, dynamic>.from(e))
          .toList()
        ..sort((a, b) =>
            ((a['scheduled_at_ms'] as num?)?.toInt() ?? 0).compareTo(
              (b['scheduled_at_ms'] as num?)?.toInt() ?? 0,
            ));
    }
  }

  void _save() {
    if (!Hive.isBoxOpen(AppConstants.hiveBoxTheme)) return;
    Hive.box(AppConstants.hiveBoxTheme).put(_hiveKey, items.value);
  }

  void startTimer() {
    loadFromCache();
    _timer?.cancel();
    dispatchDue();
    _timer = Timer.periodic(const Duration(seconds: 5), (_) => dispatchDue());
  }

  void stopTimer() {
    _timer?.cancel();
    _timer = null;
  }

  List<Map<String, dynamic>> forChat(String chatId) {
    return items.value
        .where((e) => e['chat_id']?.toString() == chatId)
        .toList();
  }

  Future<void> scheduleMessage({
    required String chatId,
    required String senderEmail,
    String receiverId = '',
    String groupName = '',
    bool isGroup = false,
    required String msg,
    required DateTime scheduledAt,
  }) async {
    final text = msg.trim();
    if (text.isEmpty || chatId.isEmpty || senderEmail.isEmpty) return;

    final entry = <String, dynamic>{
      'id': 'sched_${DateTime.now().microsecondsSinceEpoch}',
      'chat_id': chatId,
      'sender_id': senderEmail,
      'receiver_id': receiverId,
      'group_name': groupName,
      'is_group': isGroup,
      'msg': text,
      'scheduled_at_ms': scheduledAt.millisecondsSinceEpoch,
    };

    final next = List<Map<String, dynamic>>.from(items.value)..add(entry);
    next.sort((a, b) =>
        ((a['scheduled_at_ms'] as num?)?.toInt() ?? 0).compareTo(
          (b['scheduled_at_ms'] as num?)?.toInt() ?? 0,
        ));
    items.value = next;
    _save();
  }

  void cancelScheduled(String id) {
    final next =
        items.value.where((e) => e['id']?.toString() != id).toList();
    items.value = next;
    _save();
  }

  Future<void> sendNow(String id) async {
    final match = items.value
        .where((e) => e['id']?.toString() == id)
        .toList();
    if (match.isEmpty) return;
    cancelScheduled(id);
    await _dispatchOne(match.first);
  }

  Future<void> dispatchDue() async {
    if (_isDispatching || items.value.isEmpty) return;
    _isDispatching = true;
    try {
      final nowMs = DateTime.now().millisecondsSinceEpoch;
      final due = items.value
          .where((e) => ((e['scheduled_at_ms'] as num?)?.toInt() ?? 0) <= nowMs)
          .toList();
      if (due.isEmpty) return;

      final dueIds = due.map((e) => e['id']?.toString()).toSet();
      items.value =
          items.value.where((e) => !dueIds.contains(e['id']?.toString())).toList();
      _save();

      for (final entry in due) {
        await _dispatchOne(entry);
      }
    } finally {
      _isDispatching = false;
    }
  }

  Future<void> _dispatchOne(Map<String, dynamic> entry) async {
    final chatId = entry['chat_id']?.toString() ?? '';
    final senderEmail = entry['sender_id']?.toString() ?? '';
    final msg = entry['msg']?.toString() ?? '';
    final isGroup = entry['is_group'] == true;
    if (chatId.isEmpty || senderEmail.isEmpty || msg.isEmpty) return;

    if (isGroup) {
      await SyncQueueService.instance.enqueueGroupMessage(
        chatId: chatId,
        senderEmail: senderEmail,
        groupName: entry['group_name']?.toString() ?? 'Group',
        msg: msg,
        type: 'message',
      );
    } else {
      await SyncQueueService.instance.enqueueDirectMessage(
        chatId: chatId,
        senderEmail: senderEmail,
        receiverId: entry['receiver_id']?.toString() ?? '',
        msg: msg,
        type: 'message',
      );
    }
  }

  static String formatWhen(int scheduledAtMs) {
    final dt = DateTime.fromMillisecondsSinceEpoch(scheduledAtMs).toLocal();
    final diff = dt.difference(DateTime.now());
    final hh = dt.hour.toString().padLeft(2, '0');
    final mm = dt.minute.toString().padLeft(2, '0');
    if (diff.inSeconds <= 0) return 'Sending soon…';
    if (diff.inMinutes < 1) return 'In ${diff.inSeconds}s';
    if (diff.inMinutes < 60) return 'In ${diff.inMinutes}m ($hh:$mm)';
    final now = DateTime.now();
    if (dt.year == now.year && dt.month == now.month && dt.day == now.day) {
      return 'Today $hh:$mm';
    }
    return '${dt.day}/${dt.month} $hh:$mm';
  }
}
