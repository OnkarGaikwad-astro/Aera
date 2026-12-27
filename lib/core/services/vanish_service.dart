import 'dart:async';
import 'dart:convert';

import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:flutter/foundation.dart';

class VanishPayload {
  final String body;
  final int ttlSeconds;
  final int expiresAtMs;

  const VanishPayload({
    required this.body,
    required this.ttlSeconds,
    required this.expiresAtMs,
  });

  bool get isExpired => DateTime.now().millisecondsSinceEpoch >= expiresAtMs;

  int get remainingSeconds {
    final diff = expiresAtMs - DateTime.now().millisecondsSinceEpoch;
    if (diff <= 0) return 0;
    return (diff / 1000).ceil();
  }

  String get shortLabel => VanishService.formatTtl(ttlSeconds);
}

class VanishService {
  VanishService._();
  static final VanishService instance = VanishService._();

  Timer? _sweepTimer;
  final ValueNotifier<int> tick = ValueNotifier<int>(0);

  static const List<({int seconds, String label, String desc})> presets = [
    (seconds: 0, label: 'Off', desc: 'Messages stay in chat permanently'),
    (seconds: 10, label: '10 seconds', desc: 'Quick secret message'),
    (seconds: 60, label: '1 minute', desc: 'Short disappearing window'),
    (seconds: 3600, label: '1 hour', desc: 'Clears automatically after 1 hour'),
  ];

  static String formatTtl(int seconds) {
    if (seconds <= 0) return 'Off';
    if (seconds < 60) return '${seconds}s';
    if (seconds < 3600) return '${seconds ~/ 60}m';
    return '${seconds ~/ 3600}h';
  }

  static String formatRemaining(int remainingSeconds) {
    if (remainingSeconds <= 0) return '0s';
    if (remainingSeconds < 60) return '${remainingSeconds}s';
    final m = remainingSeconds ~/ 60;
    final s = remainingSeconds % 60;
    if (m < 60) return s > 0 ? '${m}m ${s}s' : '${m}m';
    final h = m ~/ 60;
    return '${h}h ${m % 60}m';
  }

  static String wrap(String body, int ttlSeconds) {
    if (ttlSeconds <= 0) return body;
    final exp = DateTime.now().millisecondsSinceEpoch + (ttlSeconds * 1000);
    return jsonEncode({
      '_v': 1,
      'ttl': ttlSeconds,
      'exp': exp,
      'body': body,
    });
  }

  static VanishPayload? tryUnwrap(String raw) {
    final trimmed = raw.trim();
    if (!trimmed.startsWith('{"_v":1,')) return null;
    try {
      final decoded = jsonDecode(trimmed);
      if (decoded is Map && decoded['_v'] == 1 && decoded['body'] != null) {
        return VanishPayload(
          body: decoded['body'].toString(),
          ttlSeconds: (decoded['ttl'] as num?)?.toInt() ?? 60,
          expiresAtMs: (decoded['exp'] as num?)?.toInt() ?? 0,
        );
      }
    } catch (_) {}
    return null;
  }

  void startSweepTimer() {
    _sweepTimer?.cancel();
    sweepNow();
    _sweepTimer = Timer.periodic(
      const Duration(seconds: 10),
      (_) {
        tick.value = tick.value + 1;
        _sweepExpiredMessages();
      },
    );
  }

  /// Runs an immediate expiry sweep (e.g. on app startup or resume from background).
  void sweepNow() {
    tick.value = tick.value + 1;
    _sweepExpiredMessages();
  }

  void stopSweepTimer() {
    _sweepTimer?.cancel();
    _sweepTimer = null;
  }

  void _sweepExpiredMessages() {
    final chatsMap = AppState.instance.allChats.value['chats'];
    if (chatsMap is! Map) return;

    final expiredByChat = <String, List<dynamic>>{};
    for (final entry in chatsMap.entries) {
      final chatId = entry.key.toString();
      final chatData = entry.value;
      if (chatData is! Map) continue;
      final msgs = chatData['messages'];
      if (msgs is! List) continue;
      for (final m in msgs) {
        if (m is! Map) continue;
        final rawMsg = m['msg']?.toString() ?? '';
        final vanish = tryUnwrap(rawMsg);
        if (vanish != null && vanish.isExpired) {
          final convoId = m['conversation_id'];
          if (convoId != null) {
            (expiredByChat[chatId] ??= []).add(convoId);
          }
        }
      }
    }

    for (final entry in expiredByChat.entries) {
      final chatId = entry.key;
      final ids = entry.value;
      AppState.instance.markPendingDeletes(chatId, ids);
      for (final id in ids) {
        if (!id.toString().startsWith('local_')) {
          unawaited(
            chatApi
                .deleteSingleMessage(chatId, id)
                .catchError((_) {}),
          );
        }
      }
    }
  }
}
