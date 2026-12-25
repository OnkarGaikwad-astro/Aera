import 'package:aera/core/constants/app_constants.dart';
import 'package:flutter/foundation.dart';
import 'package:hive_flutter/hive_flutter.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

/// Live message reactions synced over Supabase Realtime Broadcast and cached
/// locally in Hive — works for every 1-to-1 and group chat with zero DB changes.
class ReactionService {
  ReactionService._();
  static final ReactionService instance = ReactionService._();

  static const _hiveKey = 'messageReactions';
  static const List<String> quickEmojis = ['❤️', '😂', '🔥', '👍', '😮', '😢'];

  /// Structure: `{ chatId: { msgId: { userEmail: emoji } } }`
  final ValueNotifier<Map<String, Map<String, Map<String, String>>>> all =
      ValueNotifier({});

  final Map<String, RealtimeChannel> _channels = {};

  void loadFromCache() {
    if (!Hive.isBoxOpen(AppConstants.hiveBoxTheme)) return;
    final raw = Hive.box(AppConstants.hiveBoxTheme).get(_hiveKey);
    if (raw is! Map) return;
    final parsed = <String, Map<String, Map<String, String>>>{};
    raw.forEach((chatId, msgMap) {
      if (msgMap is! Map) return;
      final byMsg = <String, Map<String, String>>{};
      msgMap.forEach((msgId, usersMap) {
        if (usersMap is! Map) return;
        byMsg[msgId.toString()] = usersMap.map(
          (u, e) => MapEntry(u.toString(), e.toString()),
        );
      });
      parsed[chatId.toString()] = byMsg;
    });
    all.value = parsed;
  }

  void _save() {
    if (!Hive.isBoxOpen(AppConstants.hiveBoxTheme)) return;
    Hive.box(AppConstants.hiveBoxTheme).put(_hiveKey, all.value);
  }

  void subscribeChat(String chatId) {
    if (chatId.isEmpty || _channels.containsKey(chatId)) return;
    final ch = Supabase.instance.client.channel('reactions:$chatId');
    ch
        .onBroadcast(
          event: 'react_toggle',
          callback: (payload) {
            final msgId = payload['msg_id']?.toString() ?? '';
            final user = payload['from']?.toString() ?? '';
            final emoji = payload['emoji']?.toString() ?? '';
            if (msgId.isEmpty || user.isEmpty) return;
            _applyReaction(chatId, msgId, user, emoji, save: true);
          },
        )
        .onBroadcast(
          event: 'react_sync_req',
          callback: (_) {
            final local = all.value[chatId];
            if (local != null && local.isNotEmpty) {
              ch.sendBroadcastMessage(
                event: 'react_sync',
                payload: {'data': local},
              );
            }
          },
        )
        .onBroadcast(
          event: 'react_sync',
          callback: (payload) {
            final data = payload['data'];
            if (data is! Map) return;
            var changed = false;
            data.forEach((msgId, usersMap) {
              if (usersMap is! Map) return;
              usersMap.forEach((user, emoji) {
                _applyReaction(
                  chatId,
                  msgId.toString(),
                  user.toString(),
                  emoji.toString(),
                  save: false,
                );
                changed = true;
              });
            });
            if (changed) _save();
          },
        )
        .subscribe((status, _) {
          if (status == RealtimeSubscribeStatus.subscribed) {
            ch.sendBroadcastMessage(event: 'react_sync_req', payload: {});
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

  Map<String, String> reactionsForMessage(String chatId, String msgId) {
    return all.value[chatId]?[msgId] ?? const {};
  }

  /// Returns grouped emoji counts like `{'❤️': 2, '😂': 1}`.
  Map<String, int> groupedCounts(String chatId, String msgId) {
    final raw = reactionsForMessage(chatId, msgId);
    final counts = <String, int>{};
    for (final emoji in raw.values) {
      if (emoji.isEmpty) continue;
      counts[emoji] = (counts[emoji] ?? 0) + 1;
    }
    return counts;
  }

  void toggleReaction({
    required String chatId,
    required String msgId,
    required String userEmail,
    required String emoji,
  }) {
    if (chatId.isEmpty || msgId.isEmpty || userEmail.isEmpty) return;
    final current = reactionsForMessage(chatId, msgId)[userEmail] ?? '';
    final nextEmoji = current == emoji ? '' : emoji;
    _applyReaction(chatId, msgId, userEmail, nextEmoji, save: true);

    final ch = _channels[chatId];
    ch?.sendBroadcastMessage(
      event: 'react_toggle',
      payload: {
        'msg_id': msgId,
        'from': userEmail,
        'emoji': nextEmoji,
      },
    );
  }

  void _applyReaction(
    String chatId,
    String msgId,
    String userEmail,
    String emoji, {
    required bool save,
  }) {
    final root = Map<String, Map<String, Map<String, String>>>.from(all.value);
    final byMsg = Map<String, Map<String, String>>.from(root[chatId] ?? {});
    final byUser = Map<String, String>.from(byMsg[msgId] ?? {});
    if (emoji.isEmpty) {
      byUser.remove(userEmail);
    } else {
      byUser[userEmail] = emoji;
    }
    if (byUser.isEmpty) {
      byMsg.remove(msgId);
    } else {
      byMsg[msgId] = byUser;
    }
    if (byMsg.isEmpty) {
      root.remove(chatId);
    } else {
      root[chatId] = byMsg;
    }
    all.value = root;
    if (save) _save();
  }
}
