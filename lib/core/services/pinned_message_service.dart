import 'package:aera/core/constants/app_constants.dart';
import 'package:flutter/foundation.dart';
import 'package:hive_flutter/hive_flutter.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

/// Per-chat pinned messages synced over Supabase Realtime Broadcast and cached
/// in Hive — works for every 1-to-1 and group chat with zero DB migration.
class PinnedMessageService {
  PinnedMessageService._();
  static final PinnedMessageService instance = PinnedMessageService._();

  static const _hiveKey = 'pinnedMessagesByChat';

  /// `{ chatId: { msg_id, preview, sender_name, pinned_by, pinned_at_ms } }`
  final ValueNotifier<Map<String, Map<String, dynamic>>> pinnedByChat =
      ValueNotifier({});

  final Map<String, RealtimeChannel> _channels = {};

  void loadFromCache() {
    if (!Hive.isBoxOpen(AppConstants.hiveBoxTheme)) return;
    final raw = Hive.box(AppConstants.hiveBoxTheme).get(_hiveKey);
    if (raw is! Map) return;
    final parsed = <String, Map<String, dynamic>>{};
    raw.forEach((k, v) {
      if (v is Map) {
        parsed[k.toString()] = Map<String, dynamic>.from(v);
      }
    });
    pinnedByChat.value = parsed;
  }

  void _save() {
    if (!Hive.isBoxOpen(AppConstants.hiveBoxTheme)) return;
    Hive.box(AppConstants.hiveBoxTheme).put(_hiveKey, pinnedByChat.value);
  }

  void subscribeChat(String chatId) {
    if (chatId.isEmpty || _channels.containsKey(chatId)) return;
    final ch = Supabase.instance.client.channel('pins:$chatId');
    ch
        .onBroadcast(
          event: 'pin_update',
          callback: (payload) {
            final data = payload['pin'];
            if (data is Map) {
              _applyPin(chatId, Map<String, dynamic>.from(data));
            } else {
              _applyPin(chatId, null);
            }
          },
        )
        .onBroadcast(
          event: 'pin_sync_req',
          callback: (_) {
            final current = pinnedByChat.value[chatId];
            if (current != null) {
              ch.sendBroadcastMessage(
                event: 'pin_update',
                payload: {'pin': current},
              );
            }
          },
        )
        .subscribe((status, _) {
          if (status == RealtimeSubscribeStatus.subscribed) {
            ch.sendBroadcastMessage(event: 'pin_sync_req', payload: {});
          }
        });
    _channels[chatId] = ch;
  }

  void unsubscribeChat(String chatId) {
    final ch = _channels.remove(chatId);
    if (ch != null) {
      Supabase.instance.client.removeChannel(ch);
    }
  }

  Map<String, dynamic>? forChat(String chatId) => pinnedByChat.value[chatId];

  void pinMessage({
    required String chatId,
    required String msgId,
    required String preview,
    required String senderName,
    required String pinnedBy,
  }) {
    if (chatId.isEmpty || msgId.isEmpty) return;
    final entry = <String, dynamic>{
      'msg_id': msgId,
      'preview': preview.trim().isEmpty ? 'Pinned message' : preview.trim(),
      'sender_name': senderName,
      'pinned_by': pinnedBy,
      'pinned_at_ms': DateTime.now().millisecondsSinceEpoch,
    };
    _applyPin(chatId, entry);
    _channels[chatId]?.sendBroadcastMessage(
      event: 'pin_update',
      payload: {'pin': entry},
    );
  }

  void unpinMessage(String chatId) {
    if (chatId.isEmpty) return;
    _applyPin(chatId, null);
    _channels[chatId]?.sendBroadcastMessage(
      event: 'pin_update',
      payload: {'pin': null},
    );
  }

  void _applyPin(String chatId, Map<String, dynamic>? entry) {
    final next = Map<String, Map<String, dynamic>>.from(pinnedByChat.value);
    if (entry == null) {
      next.remove(chatId);
    } else {
      next[chatId] = entry;
    }
    pinnedByChat.value = next;
    _save();
  }
}
