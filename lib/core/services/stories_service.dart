import 'package:aera/core/constants/app_constants.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_cache_manager/flutter_cache_manager.dart';
import 'package:hive_flutter/hive_flutter.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

class AeraStory {
  final String id;
  final String userId;
  final String userName;
  final String avatarUrl;
  final String text;
  final String imageUrl;
  final int paletteIndex;
  final int createdAtMs;
  final int expiresAtMs;

  const AeraStory({
    required this.id,
    required this.userId,
    required this.userName,
    required this.avatarUrl,
    required this.text,
    required this.imageUrl,
    required this.paletteIndex,
    required this.createdAtMs,
    required this.expiresAtMs,
  });

  bool get isExpired => DateTime.now().millisecondsSinceEpoch >= expiresAtMs;
  bool get isPhoto => imageUrl.isNotEmpty;

  Map<String, dynamic> toJson() => {
        'id': id,
        'user_id': userId,
        'user_name': userName,
        'avatar_url': avatarUrl,
        'text': text,
        'image_url': imageUrl,
        'palette_index': paletteIndex,
        'created_at_ms': createdAtMs,
        'expires_at_ms': expiresAtMs,
      };

  static AeraStory? fromJson(Map raw) {
    final id = raw['id']?.toString() ?? '';
    final uid = raw['user_id']?.toString() ?? '';
    final text = raw['text']?.toString().trim() ?? '';
    final img = raw['image_url']?.toString().trim() ?? '';
    final exp = (raw['expires_at_ms'] as num?)?.toInt() ?? 0;
    if (id.isEmpty || uid.isEmpty || (text.isEmpty && img.isEmpty)) return null;
    return AeraStory(
      id: id,
      userId: uid,
      userName: raw['user_name']?.toString() ?? uid,
      avatarUrl: raw['avatar_url']?.toString() ?? AppConstants.defaultAvatarUrl,
      text: text,
      imageUrl: img,
      paletteIndex: ((raw['palette_index'] as num?)?.toInt() ?? 0).clamp(0, 3),
      createdAtMs: (raw['created_at_ms'] as num?)?.toInt() ??
          DateTime.now().millisecondsSinceEpoch,
      expiresAtMs: exp,
    );
  }
}

/// 24-hour Stories (text cards with zero egress or compressed photo stories)
/// synced over Supabase Realtime Broadcast and cached in Hive.
class StoriesService {
  StoriesService._();
  static final StoriesService instance = StoriesService._();

  static const _storiesHiveKey = 'aeraStories';
  static const _viewedHiveKey = 'aeraViewedStoryIds';
  static const int ttlMs = 24 * 60 * 60 * 1000;

  final ValueNotifier<List<AeraStory>> stories = ValueNotifier(const []);
  final ValueNotifier<Set<String>> viewedIds = ValueNotifier(const {});
  final Set<String> _prefetchedUrls = {};
  RealtimeChannel? _channel;

  void _prefetch(String url) {
    if (kIsWeb || url.isEmpty || !_prefetchedUrls.add(url)) return;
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

    final raw = box.get(_storiesHiveKey);
    if (raw is List) {
      final parsed = <AeraStory>[];
      for (final item in raw) {
        if (item is Map) {
          final st = AeraStory.fromJson(item);
          if (st != null && !st.isExpired) parsed.add(st);
        }
      }
      parsed.sort((a, b) => b.createdAtMs.compareTo(a.createdAtMs));
      stories.value = parsed;
      for (final s in parsed) {
        if (s.isPhoto) _prefetch(s.imageUrl);
      }
    }

    final rawViewed = box.get(_viewedHiveKey);
    if (rawViewed is List) {
      viewedIds.value = rawViewed.map((e) => e.toString()).toSet();
    }
  }

  void _save() {
    if (!Hive.isBoxOpen(AppConstants.hiveBoxTheme)) return;
    final box = Hive.box(AppConstants.hiveBoxTheme);
    final active = stories.value.where((s) => !s.isExpired).toList();
    box.put(_storiesHiveKey, active.map((s) => s.toJson()).toList());
    final ids = viewedIds.value.toList();
    box.put(
      _viewedHiveKey,
      ids.length > 200 ? ids.sublist(ids.length - 200) : ids,
    );
  }

  void subscribe() {
    if (_channel != null) return;
    final ch = Supabase.instance.client.channel('aera_stories_global');
    ch
        .onBroadcast(
          event: 'story_add',
          callback: (payload) {
            final raw = payload['story'];
            if (raw is Map) {
              final st = AeraStory.fromJson(raw);
              if (st != null && !st.isExpired) _upsert(st);
            }
          },
        )
        .onBroadcast(
          event: 'story_delete',
          callback: (payload) {
            final id = payload['id']?.toString() ?? '';
            if (id.isNotEmpty) _removeLocal(id);
          },
        )
        .onBroadcast(
          event: 'story_sync_req',
          callback: (_) {
            final active = stories.value
                .where((s) => !s.isExpired)
                .take(40)
                .map((s) => s.toJson())
                .toList();
            if (active.isNotEmpty) {
              ch.sendBroadcastMessage(
                event: 'story_sync',
                payload: {'stories': active},
              );
            }
          },
        )
        .onBroadcast(
          event: 'story_sync',
          callback: (payload) {
            final list = payload['stories'];
            if (list is! List) return;
            var changed = false;
            final byId = <String, AeraStory>{
              for (final s in stories.value)
                if (!s.isExpired) s.id: s,
            };
            for (final item in list) {
              if (item is! Map) continue;
              final st = AeraStory.fromJson(item);
              if (st == null || st.isExpired) continue;
              if (!byId.containsKey(st.id)) {
                byId[st.id] = st;
                if (st.isPhoto) _prefetch(st.imageUrl);
                changed = true;
              }
            }
            if (changed) {
              final next = byId.values.toList()
                ..sort((a, b) => b.createdAtMs.compareTo(a.createdAtMs));
              stories.value = next;
              _save();
            }
          },
        )
        .subscribe((status, _) {
          if (status == RealtimeSubscribeStatus.subscribed) {
            ch.sendBroadcastMessage(event: 'story_sync_req', payload: {});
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

  void addStory({
    required String userId,
    required String userName,
    required String avatarUrl,
    String text = '',
    String imageUrl = '',
    int paletteIndex = 0,
  }) {
    final cleanText = text.trim();
    if (userId.isEmpty || (cleanText.isEmpty && imageUrl.isEmpty)) return;
    final now = DateTime.now().millisecondsSinceEpoch;
    final story = AeraStory(
      id: 'story_${now}_${userId.hashCode.abs()}',
      userId: userId,
      userName: userName,
      avatarUrl: avatarUrl,
      text: cleanText,
      imageUrl: imageUrl,
      paletteIndex: paletteIndex.clamp(0, 3),
      createdAtMs: now,
      expiresAtMs: now + ttlMs,
    );
    _upsert(story);
    _channel?.sendBroadcastMessage(
      event: 'story_add',
      payload: {'story': story.toJson()},
    );
  }

  void deleteStory(String id) {
    _removeLocal(id);
    _channel?.sendBroadcastMessage(
      event: 'story_delete',
      payload: {'id': id},
    );
  }

  void markViewed(String id) {
    if (id.isEmpty || viewedIds.value.contains(id)) return;
    final next = Set<String>.from(viewedIds.value)..add(id);
    viewedIds.value = next;
    _save();
  }

  void _upsert(AeraStory story) {
    if (story.isPhoto) _prefetch(story.imageUrl);
    final next = stories.value
        .where((s) => !s.isExpired && s.id != story.id)
        .toList()
      ..add(story)
      ..sort((a, b) => b.createdAtMs.compareTo(a.createdAtMs));
    stories.value = next;
    _save();
  }

  void _removeLocal(String id) {
    final next = stories.value.where((s) => s.id != id).toList();
    if (next.length != stories.value.length) {
      stories.value = next;
      _save();
    }
  }
}
