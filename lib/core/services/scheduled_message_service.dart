import 'dart:async';

import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/sync_queue_service.dart';
import 'package:flutter/foundation.dart';
import 'package:hive_flutter/hive_flutter.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

class ScheduledMessageService {
  ScheduledMessageService._();
  static final ScheduledMessageService instance = ScheduledMessageService._();

  static const _hiveKey = 'scheduledMessages';

  final ValueNotifier<List<Map<String, dynamic>>> items =
      ValueNotifier<List<Map<String, dynamic>>>([]);
  Timer? _timer;
  Timer? _wakeupTimer;
  bool _isDispatching = false;
  bool _serverAvailable = true;

  SupabaseClient get _db => Supabase.instance.client;

  void loadFromCache() {
    if (!Hive.isBoxOpen(AppConstants.hiveBoxTheme)) return;
    final raw = Hive.box(AppConstants.hiveBoxTheme).get(_hiveKey);
    if (raw is List) {
      final list = raw
          .whereType<Map>()
          .map((e) => Map<String, dynamic>.from(e))
          .toList()
        ..sort(_byTime);
      items.value = list;
    }
  }

  int _byTime(Map<String, dynamic> a, Map<String, dynamic> b) =>
      ((a['scheduled_at_ms'] as num?)?.toInt() ?? 0).compareTo(
        (b['scheduled_at_ms'] as num?)?.toInt() ?? 0,
      );

  void _save() {
    if (!Hive.isBoxOpen(AppConstants.hiveBoxTheme)) return;
    Hive.box(AppConstants.hiveBoxTheme).put(_hiveKey, items.value);
  }

  void startTimer() {
    loadFromCache();
    _timer?.cancel();
    unawaited(syncFromServer());
    dispatchDue();
    _scheduleNextWakeup();
    _timer = Timer.periodic(const Duration(seconds: 30), (_) {
      unawaited(syncFromServer());
      dispatchDue();
    });
  }

  void stopTimer() {
    _timer?.cancel();
    _timer = null;
    _wakeupTimer?.cancel();
    _wakeupTimer = null;
  }

  void _scheduleNextWakeup() {
    _wakeupTimer?.cancel();
    if (items.value.isEmpty) return;
    final soonest =
        ((items.value.first['scheduled_at_ms'] as num?)?.toInt() ?? 0);
    final waitMs = soonest - DateTime.now().millisecondsSinceEpoch;
    // Only schedule a one-shot wakeup for FUTURE messages to avoid tight polling
    // loops when a message is already overdue waiting for pg_cron.
    if (waitMs <= 0) return;
    final delay = Duration(
      milliseconds: (waitMs + 2000).clamp(2000, 60000),
    );
    _wakeupTimer = Timer(delay, () {
      unawaited(syncFromServer());
      dispatchDue();
    });
  }

  List<Map<String, dynamic>> forChat(String chatId) {
    return items.value
        .where((e) => e['chat_id']?.toString() == chatId)
        .toList();
  }

  /// Pulls pending server-scheduled messages for the signed-in user.
  Future<void> syncFromServer() async {
    final me = AuthService.instance.currentEmail;
    if (me == null || me.isEmpty) return;
    try {
      final rows = await _db
          .from('scheduled_messages')
          .select()
          .eq('sender_id', me)
          .eq('status', 'pending')
          .order('scheduled_at', ascending: true);

      _serverAvailable = true;
      final serverItems = rows.map<Map<String, dynamic>>((row) {
        final dt = DateTime.tryParse(row['scheduled_at']?.toString() ?? '');
        final createdDt = DateTime.tryParse(row['created_at']?.toString() ?? '');
        return {
          'id': row['id']?.toString() ?? '',
          'chat_id': row['chat_id']?.toString() ?? '',
          'sender_id': row['sender_id']?.toString() ?? '',
          'receiver_id': row['receiver_id']?.toString() ?? '',
          'group_name': row['group_name']?.toString() ?? '',
          'is_group': row['is_group'] == true,
          'msg': row['msg']?.toString() ?? '',
          'scheduled_at_ms': dt?.millisecondsSinceEpoch ?? 0,
          'created_at_ms': createdDt?.millisecondsSinceEpoch ?? 0,
          'synced': true,
        };
      }).toList();

      // Only keep local-only unsynced entries that don't already match a server row.
      final serverIds = serverItems.map((e) => e['id']?.toString()).toSet();
      final unsyncedLocal = items.value.where((e) {
        if (e['synced'] == true) return false;
        if (serverIds.contains(e['id']?.toString())) return false;
        final chatId = e['chat_id']?.toString();
        final msg = e['msg']?.toString();
        final dueMs = (e['scheduled_at_ms'] as num?)?.toInt() ?? 0;
        final alreadyOnServer = serverItems.any((s) =>
            s['chat_id']?.toString() == chatId &&
            s['msg']?.toString() == msg &&
            (((s['scheduled_at_ms'] as num?)?.toInt() ?? 0) - dueMs).abs() <
                5000);
        return !alreadyOnServer;
      }).toList();
      final merged = [...serverItems, ...unsyncedLocal]..sort(_byTime);
      items.value = merged;
      _save();
      _scheduleNextWakeup();
    } catch (_) {
      // Table not created yet or offline — stay seamlessly on local cache.
      _serverAvailable = false;
    }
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

    final nowMs = DateTime.now().millisecondsSinceEpoch;
    final localId = 'sched_${DateTime.now().microsecondsSinceEpoch}';
    final entry = <String, dynamic>{
      'id': localId,
      'chat_id': chatId,
      'sender_id': senderEmail,
      'receiver_id': receiverId,
      'group_name': groupName,
      'is_group': isGroup,
      'msg': text,
      'scheduled_at_ms': scheduledAt.millisecondsSinceEpoch,
      'created_at_ms': nowMs,
      'synced': false,
    };

    // Optimistically add to UI cache
    items.value = (List<Map<String, dynamic>>.from(items.value)..add(entry))
      ..sort(_byTime);
    _save();
    _scheduleNextWakeup();

    // Persist directly to Supabase so pg_cron sends it even if device is offline
    try {
      final inserted = await _db
          .from('scheduled_messages')
          .insert({
            'chat_id': chatId,
            'sender_id': senderEmail,
            'receiver_id': receiverId,
            'group_name': groupName,
            'is_group': isGroup,
            'msg': text,
            'scheduled_at': scheduledAt.toUtc().toIso8601String(),
            'status': 'pending',
          })
          .select('id')
          .single();

      _serverAvailable = true;
      final serverId = inserted['id']?.toString();
      if (serverId != null && serverId.isNotEmpty) {
        items.value = items.value.map((e) {
          if (e['id']?.toString() == localId) {
            return {...e, 'id': serverId, 'synced': true};
          }
          return e;
        }).toList()
          ..sort(_byTime);
        _save();
      }
    } catch (_) {
      _serverAvailable = false;
    }
  }

  void cancelScheduled(String id) {
    final match =
        items.value.where((e) => e['id']?.toString() == id).toList();
    items.value =
        items.value.where((e) => e['id']?.toString() != id).toList();
    _save();

    if (match.isNotEmpty && match.first['synced'] == true) {
      unawaited(
        _db
            .from('scheduled_messages')
            .delete()
            .eq('id', id)
            .catchError((_) {}),
      );
    }
  }

  Future<void> sendNow(String id) async {
    final match =
        items.value.where((e) => e['id']?.toString() == id).toList();
    if (match.isEmpty) return;
    cancelScheduled(id);
    await _dispatchOne(match.first);
  }

  /// Immediately clears a matching scheduled bubble the instant the real
  /// message arrives over Realtime (zero extra API requests).
  void markDelivered({
    required String chatId,
    required String msg,
  }) {
    if (items.value.isEmpty) return;
    final trimmed = msg.trim();
    final nowMs = DateTime.now().millisecondsSinceEpoch;
    final next = items.value.where((e) {
      final matches = e['chat_id']?.toString() == chatId &&
          (e['msg']?.toString().trim() ?? '') == trimmed &&
          ((e['scheduled_at_ms'] as num?)?.toInt() ?? 0) <= nowMs + 15000;
      return !matches;
    }).toList();
    if (next.length != items.value.length) {
      items.value = next;
      _save();
      _scheduleNextWakeup();
    }
  }

  /// Only client-dispatches local-only (unsynced) rows when the server table is
  /// unavailable. Server-synced rows are delivered exclusively by Supabase
  /// pg_cron so multiple devices/tabs never double-send.
  Future<void> dispatchDue() async {
    if (_isDispatching || items.value.isEmpty) return;
    _isDispatching = true;
    try {
      final nowMs = DateTime.now().millisecondsSinceEpoch;
      final localDue = items.value.where((e) {
        final dueMs = (e['scheduled_at_ms'] as num?)?.toInt() ?? 0;
        if (dueMs > nowMs) return false;
        return e['synced'] != true && !_serverAvailable;
      }).toList();
      if (localDue.isEmpty) return;

      final dueIds = localDue.map((e) => e['id']?.toString()).toSet();
      items.value = items.value
          .where((e) => !dueIds.contains(e['id']?.toString()))
          .toList();
      _save();

      for (final entry in localDue) {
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

  static String formatClockTime(int scheduledAtMs) {
    final dt = DateTime.fromMillisecondsSinceEpoch(scheduledAtMs).toLocal();
    final now = DateTime.now();
    final hh = dt.hour.toString().padLeft(2, '0');
    final mm = dt.minute.toString().padLeft(2, '0');
    if (dt.year == now.year && dt.month == now.month && dt.day == now.day) {
      return '$hh:$mm';
    }
    return '${dt.day}/${dt.month} $hh:$mm';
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
