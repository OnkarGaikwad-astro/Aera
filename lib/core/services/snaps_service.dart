import 'package:aera/core/constants/app_constants.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_cache_manager/flutter_cache_manager.dart';
import 'package:hive_flutter/hive_flutter.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

class AeraSnap {
  final String id;
  final String senderId;
  final String senderName;
  final String senderAvatar;
  final String recipientId;
  final String imageUrl;
  final String caption;
  final int durationSeconds;
  final int createdAtMs;
  final int expiresAtMs;

  const AeraSnap({
    required this.id,
    required this.senderId,
    required this.senderName,
    required this.senderAvatar,
    required this.recipientId,
    required this.imageUrl,
    required this.caption,
    required this.durationSeconds,
    required this.createdAtMs,
    required this.expiresAtMs,
  });

  bool get isExpired => DateTime.now().millisecondsSinceEpoch >= expiresAtMs;

  Map<String, dynamic> toJson() => {
        'id': id,
        'sender_id': senderId,
        'sender_name': senderName,
        'sender_avatar': senderAvatar,
        'recipient_id': recipientId,
        'image_url': imageUrl,
        'caption': caption,
        'duration_s': durationSeconds,
        'created_at_ms': createdAtMs,
        'expires_at_ms': expiresAtMs,
      };

  static AeraSnap? fromJson(Map raw) {
    final id = raw['id']?.toString() ?? '';
    final senderId = raw['sender_id']?.toString() ?? '';
    final recipientId = raw['recipient_id']?.toString() ?? '';
    final imageUrl = raw['image_url']?.toString() ?? '';
    final exp = (raw['expires_at_ms'] as num?)?.toInt() ?? 0;
    if (id.isEmpty || senderId.isEmpty || recipientId.isEmpty || imageUrl.isEmpty) {
      return null;
    }
    return AeraSnap(
      id: id,
      senderId: senderId,
      senderName: raw['sender_name']?.toString() ?? senderId,
      senderAvatar:
          raw['sender_avatar']?.toString() ?? AppConstants.defaultAvatarUrl,
      recipientId: recipientId,
      imageUrl: imageUrl,
      caption: raw['caption']?.toString() ?? '',
      durationSeconds: ((raw['duration_s'] as num?)?.toInt() ?? 7).clamp(3, 15),
      createdAtMs: (raw['created_at_ms'] as num?)?.toInt() ??
          DateTime.now().millisecondsSinceEpoch,
      expiresAtMs: exp,
    );
  }
}

/// Snapchat-style ephemeral photo snaps synced over Supabase Realtime Broadcast
/// and cached locally in Hive (zero extra DB table required).
class SnapsService {
  SnapsService._();
  static final SnapsService instance = SnapsService._();

  static const _snapsHiveKey = 'aeraSnaps';
  static const _openedHiveKey = 'aeraOpenedSnapIds';
  static const _openedTimesHiveKey = 'aeraOpenedSnapTimes';
  static const _replayedHiveKey = 'aeraReplayedSnapIds';
  static const int ttlMs = 24 * 60 * 60 * 1000;
  static const int replayWindowMs = 60 * 60 * 1000; // 1 hour

  final ValueNotifier<List<AeraSnap>> snaps = ValueNotifier(const []);
  final ValueNotifier<Set<String>> openedIds = ValueNotifier(const {});
  final ValueNotifier<Map<String, int>> openedAtMs = ValueNotifier(const {});
  final ValueNotifier<Set<String>> replayedIds = ValueNotifier(const {});
  final Set<String> _prefetchedUrls = {};
  RealtimeChannel? _channel;

  void _prefetch(String url) {
    if (kIsWeb || url.isEmpty || !_prefetchedUrls.add(url)) return;
    // Warm disk cache immediately so opening a Wisp is instant.
    () async {
      try {
        await DefaultCacheManager().getSingleFile(url);
      } catch (_) {
        _prefetchedUrls.remove(url);
      }
    }();
  }

  void loadFromCache() {
    if (!Hive.isBoxOpen(AppConstants.hiveBoxTheme)) return;
    final box = Hive.box(AppConstants.hiveBoxTheme);

    final rawSnaps = box.get(_snapsHiveKey);
    if (rawSnaps is List) {
      final parsed = <AeraSnap>[];
      for (final item in rawSnaps) {
        if (item is Map) {
          final snap = AeraSnap.fromJson(item);
          if (snap != null && !snap.isExpired) parsed.add(snap);
        }
      }
      parsed.sort((a, b) => b.createdAtMs.compareTo(a.createdAtMs));
      snaps.value = parsed;
      for (final s in parsed) {
        _prefetch(s.imageUrl);
      }
    }

    final rawOpened = box.get(_openedHiveKey);
    if (rawOpened is List) {
      openedIds.value = rawOpened.map((e) => e.toString()).toSet();
    }

    final rawTimes = box.get(_openedTimesHiveKey);
    if (rawTimes is Map) {
      final parsedTimes = <String, int>{};
      rawTimes.forEach((k, v) {
        final ms = (v as num?)?.toInt();
        if (ms != null) parsedTimes[k.toString()] = ms;
      });
      openedAtMs.value = parsedTimes;
    }

    final rawReplayed = box.get(_replayedHiveKey);
    if (rawReplayed is List) {
      replayedIds.value = rawReplayed.map((e) => e.toString()).toSet();
    }
  }

  void _save() {
    if (!Hive.isBoxOpen(AppConstants.hiveBoxTheme)) return;
    final box = Hive.box(AppConstants.hiveBoxTheme);
    final active = snaps.value.where((s) => !s.isExpired).toList();
    box.put(_snapsHiveKey, active.map((s) => s.toJson()).toList());
    // Keep only IDs of active snaps or recent ones (capped at 200).
    final ids = openedIds.value.toList();
    box.put(
      _openedHiveKey,
      ids.length > 200 ? ids.sublist(ids.length - 200) : ids,
    );
    box.put(_openedTimesHiveKey, openedAtMs.value);
    final rIds = replayedIds.value.toList();
    box.put(
      _replayedHiveKey,
      rIds.length > 200 ? rIds.sublist(rIds.length - 200) : rIds,
    );
  }

  void subscribe() {
    if (_channel != null) return;
    final ch = Supabase.instance.client.channel('aera_snaps_global');
    ch
        .onBroadcast(
          event: 'snap_send',
          callback: (payload) {
            final raw = payload['snap'];
            if (raw is Map) {
              final snap = AeraSnap.fromJson(raw);
              if (snap != null && !snap.isExpired) {
                _upsertSnap(snap);
              }
            }
          },
        )
        .onBroadcast(
          event: 'snap_opened',
          callback: (payload) {
            final id = payload['snap_id']?.toString() ?? '';
            if (id.isNotEmpty) _markOpenedLocal(id);
          },
        )
        .onBroadcast(
          event: 'snap_sync_req',
          callback: (_) {
            final active = snaps.value
                .where((s) => !s.isExpired)
                .take(40)
                .map((s) => s.toJson())
                .toList();
            if (active.isNotEmpty) {
              ch.sendBroadcastMessage(
                event: 'snap_sync',
                payload: {'snaps': active},
              );
            }
          },
        )
        .onBroadcast(
          event: 'snap_sync',
          callback: (payload) {
            final list = payload['snaps'];
            if (list is! List) return;
            var changed = false;
            final byId = <String, AeraSnap>{
              for (final s in snaps.value)
                if (!s.isExpired) s.id: s,
            };
            for (final item in list) {
              if (item is! Map) continue;
              final snap = AeraSnap.fromJson(item);
              if (snap == null || snap.isExpired) continue;
              if (!byId.containsKey(snap.id)) {
                byId[snap.id] = snap;
                _prefetch(snap.imageUrl);
                changed = true;
              }
            }
            if (changed) {
              final next = byId.values.toList()
                ..sort((a, b) => b.createdAtMs.compareTo(a.createdAtMs));
              snaps.value = next;
              _save();
            }
          },
        )
        .subscribe((status, _) {
          if (status == RealtimeSubscribeStatus.subscribed) {
            ch.sendBroadcastMessage(event: 'snap_sync_req', payload: {});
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

  void sendSnap({
    required String senderId,
    required String senderName,
    required String senderAvatar,
    required List<String> recipientIds,
    required String imageUrl,
    String caption = '',
    int durationSeconds = 7,
  }) {
    final now = DateTime.now().millisecondsSinceEpoch;
    for (final rid in recipientIds) {
      if (rid.isEmpty) continue;
      final snap = AeraSnap(
        id: 'snap_${now}_${rid.hashCode.abs()}',
        senderId: senderId,
        senderName: senderName,
        senderAvatar: senderAvatar,
        recipientId: rid,
        imageUrl: imageUrl,
        caption: caption.trim(),
        durationSeconds: durationSeconds.clamp(3, 15),
        createdAtMs: now,
        expiresAtMs: now + ttlMs,
      );
      _upsertSnap(snap);
      _channel?.sendBroadcastMessage(
        event: 'snap_send',
        payload: {'snap': snap.toJson()},
      );
    }
  }

  void markOpened(String snapId) {
    if (snapId.isEmpty) return;
    _markOpenedLocal(snapId);
    _channel?.sendBroadcastMessage(
      event: 'snap_opened',
      payload: {'snap_id': snapId},
    );
  }

  int unopenedCountFor(String myEmail) {
    if (myEmail.isEmpty) return 0;
    final opened = openedIds.value;
    return snaps.value
        .where((s) =>
            !s.isExpired &&
            s.recipientId == myEmail &&
            !opened.contains(s.id))
        .length;
  }

  void _upsertSnap(AeraSnap snap) {
    _prefetch(snap.imageUrl);
    final next = snaps.value
        .where((s) => !s.isExpired && s.id != snap.id)
        .toList()
      ..add(snap)
      ..sort((a, b) => b.createdAtMs.compareTo(a.createdAtMs));
    snaps.value = next;
    _save();
  }

  bool canReplay(AeraSnap snap) {
    if (!openedIds.value.contains(snap.id)) return false;
    if (replayedIds.value.contains(snap.id)) return false;
    final openedTime = openedAtMs.value[snap.id];
    if (openedTime == null) return false;
    return DateTime.now().millisecondsSinceEpoch - openedTime <= replayWindowMs;
  }

  void markReplayed(String snapId) {
    if (snapId.isEmpty || replayedIds.value.contains(snapId)) return;
    final next = Set<String>.from(replayedIds.value)..add(snapId);
    replayedIds.value = next;
    _save();
  }

  void _markOpenedLocal(String snapId) {
    if (openedIds.value.contains(snapId)) return;
    final next = Set<String>.from(openedIds.value)..add(snapId);
    openedIds.value = next;
    final nextTimes = Map<String, int>.from(openedAtMs.value)
      ..putIfAbsent(snapId, () => DateTime.now().millisecondsSinceEpoch);
    openedAtMs.value = nextTimes;
    _save();
  }
}
