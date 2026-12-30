import 'package:aera/core/constants/app_constants.dart';
import 'package:flutter/foundation.dart';
import 'package:hive_flutter/hive_flutter.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

class AeraNote {
  final String userId;
  final String userName;
  final String avatarUrl;
  final String text;
  final int expiresAtMs;

  const AeraNote({
    required this.userId,
    required this.userName,
    required this.avatarUrl,
    required this.text,
    required this.expiresAtMs,
  });

  bool get isExpired => DateTime.now().millisecondsSinceEpoch >= expiresAtMs;

  Map<String, dynamic> toJson() => {
        'user_id': userId,
        'user_name': userName,
        'avatar_url': avatarUrl,
        'text': text,
        'expires_at_ms': expiresAtMs,
      };

  static AeraNote? fromJson(Map raw) {
    final uid = raw['user_id']?.toString() ?? '';
    final text = raw['text']?.toString().trim() ?? '';
    final exp = (raw['expires_at_ms'] as num?)?.toInt() ?? 0;
    if (uid.isEmpty || text.isEmpty) return null;
    return AeraNote(
      userId: uid,
      userName: raw['user_name']?.toString() ?? uid,
      avatarUrl: raw['avatar_url']?.toString() ?? AppConstants.defaultAvatarUrl,
      text: text,
      expiresAtMs: exp,
    );
  }
}

/// 24-hour 60-character status notes synced over Supabase Realtime Broadcast
/// and cached locally in Hive — zero image egress and zero DB table required.
class NotesService {
  NotesService._();
  static final NotesService instance = NotesService._();

  static const _hiveKey = 'aeraNotes';
  static const int maxLength = 60;
  static const int ttlMs = 24 * 60 * 60 * 1000;

  final ValueNotifier<Map<String, AeraNote>> notes = ValueNotifier({});
  RealtimeChannel? _channel;

  void loadFromCache() {
    if (!Hive.isBoxOpen(AppConstants.hiveBoxTheme)) return;
    final raw = Hive.box(AppConstants.hiveBoxTheme).get(_hiveKey);
    if (raw is! Map) return;
    final parsed = <String, AeraNote>{};
    raw.forEach((k, v) {
      if (v is Map) {
        final note = AeraNote.fromJson(v);
        if (note != null && !note.isExpired) {
          parsed[k.toString()] = note;
        }
      }
    });
    notes.value = parsed;
  }

  void _save() {
    if (!Hive.isBoxOpen(AppConstants.hiveBoxTheme)) return;
    final serialized = <String, Map<String, dynamic>>{};
    notes.value.forEach((k, v) {
      if (!v.isExpired) serialized[k] = v.toJson();
    });
    Hive.box(AppConstants.hiveBoxTheme).put(_hiveKey, serialized);
  }

  void subscribe() {
    if (_channel != null) return;
    final ch = Supabase.instance.client.channel('aera_notes_global');
    ch
        .onBroadcast(
          event: 'note_set',
          callback: (payload) {
            final raw = payload['note'];
            if (raw is Map) {
              final note = AeraNote.fromJson(raw);
              if (note != null && !note.isExpired) {
                _apply(note.userId, note);
              }
            }
          },
        )
        .onBroadcast(
          event: 'note_clear',
          callback: (payload) {
            final uid = payload['user_id']?.toString() ?? '';
            if (uid.isNotEmpty) _apply(uid, null);
          },
        )
        .onBroadcast(
          event: 'note_sync_req',
          callback: (_) {
            final active = notes.value.values
                .where((n) => !n.isExpired)
                .map((n) => n.toJson())
                .toList();
            if (active.isNotEmpty) {
              ch.sendBroadcastMessage(
                event: 'note_sync',
                payload: {'notes': active},
              );
            }
          },
        )
        .onBroadcast(
          event: 'note_sync',
          callback: (payload) {
            final list = payload['notes'];
            if (list is! List) return;
            var changed = false;
            final next = Map<String, AeraNote>.from(notes.value);
            for (final item in list) {
              if (item is! Map) continue;
              final note = AeraNote.fromJson(item);
              if (note == null || note.isExpired) continue;
              final existing = next[note.userId];
              if (existing == null || note.expiresAtMs > existing.expiresAtMs) {
                next[note.userId] = note;
                changed = true;
              }
            }
            if (changed) {
              notes.value = next;
              _save();
            }
          },
        )
        .subscribe((status, _) {
          if (status == RealtimeSubscribeStatus.subscribed) {
            ch.sendBroadcastMessage(event: 'note_sync_req', payload: {});
          }
        });
    _channel = ch;
  }

  void disposeChannel() {
    if (_channel != null) {
      Supabase.instance.client.removeChannel(_channel!);
      _channel = null;
    }
  }

  void setNote({
    required String userId,
    required String userName,
    required String avatarUrl,
    required String text,
  }) {
    final clean = text.trim();
    if (userId.isEmpty) return;
    if (clean.isEmpty) {
      clearNote(userId);
      return;
    }
    final clipped =
        clean.length > maxLength ? clean.substring(0, maxLength) : clean;
    final note = AeraNote(
      userId: userId,
      userName: userName,
      avatarUrl: avatarUrl,
      text: clipped,
      expiresAtMs: DateTime.now().millisecondsSinceEpoch + ttlMs,
    );
    _apply(userId, note);
    _channel?.sendBroadcastMessage(
      event: 'note_set',
      payload: {'note': note.toJson()},
    );
  }

  void clearNote(String userId) {
    if (userId.isEmpty) return;
    _apply(userId, null);
    _channel?.sendBroadcastMessage(
      event: 'note_clear',
      payload: {'user_id': userId},
    );
  }

  void _apply(String userId, AeraNote? note) {
    final next = Map<String, AeraNote>.from(notes.value);
    if (note == null || note.isExpired) {
      next.remove(userId);
    } else {
      next[userId] = note;
    }
    notes.value = next;
    _save();
  }
}
