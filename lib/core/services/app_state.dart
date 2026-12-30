import 'dart:async';

import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/scheduled_message_service.dart';
import 'package:aera/core/services/avatar_cache_service.dart';
import 'package:aera/core/services/chat_image_cache_service.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:flutter/foundation.dart';
import 'package:hive_flutter/hive_flutter.dart';

class AppState {
  AppState._();
  static final AppState instance = AppState._();

  final ValueNotifier<Map<String, dynamic>> contacts =
      ValueNotifier<Map<String, dynamic>>(<String, dynamic>{});

  /// Structure: `{'chats': { chatId: {'chat_id': ..., 'message_count': int, 'messages': List<Map<String, dynamic>>} }}`
  final ValueNotifier<Map<String, dynamic>> allChats =
      ValueNotifier<Map<String, dynamic>>(
        <String, dynamic>{'chats': <String, dynamic>{}},
      );

  final ValueNotifier<Map<String, dynamic>> allUsers =
      ValueNotifier<Map<String, dynamic>>(<String, dynamic>{});

  final ValueNotifier<List<String>> apiKeys = ValueNotifier<List<String>>([]);

  final ValueNotifier<Map<String, bool>> onlineUsers =
      ValueNotifier<Map<String, bool>>({});
  final ValueNotifier<Map<String, String>> typingChats =
      ValueNotifier<Map<String, String>>({});
  final Map<String, Timer> _typingExpiryTimers = {};
  final Set<String> _pendingDeletedKeys = {};

  final ValueNotifier<bool> isDark = ValueNotifier<bool>(true);
  final ValueNotifier<bool> amoledMode = ValueNotifier<bool>(false);
  final ValueNotifier<bool> soundEnabled = ValueNotifier<bool>(true);
  final ValueNotifier<bool> readReceiptsEnabled = ValueNotifier<bool>(true);
  final ValueNotifier<bool> onlineStatusEnabled = ValueNotifier<bool>(true);
  final ValueNotifier<bool> typingIndicatorsEnabled = ValueNotifier<bool>(true);
  final ValueNotifier<bool> hapticsEnabled = ValueNotifier<bool>(true);
  final ValueNotifier<bool> enterToSend = ValueNotifier<bool>(false);
  final ValueNotifier<bool> autoDownloadMedia = ValueNotifier<bool>(true);
  final ValueNotifier<bool> inAppNotifications = ValueNotifier<bool>(true);
  final ValueNotifier<bool> notificationPreviewsEnabled =
      ValueNotifier<bool>(true);
  final ValueNotifier<bool> swipeToReplyEnabled = ValueNotifier<bool>(true);
  final ValueNotifier<bool> showOnlineStrip = ValueNotifier<bool>(false);
  final ValueNotifier<bool> showHomeNotes = ValueNotifier<bool>(false);
  final ValueNotifier<bool> smartBubbleGrouping = ValueNotifier<bool>(false);
  final ValueNotifier<int> imageQuality = ValueNotifier<int>(35);
  final ValueNotifier<bool> aiContextEnabled = ValueNotifier<bool>(true);
  final ValueNotifier<int> aiContextDepth = ValueNotifier<int>(8);
  final ValueNotifier<bool> aiAutoReplyImages = ValueNotifier<bool>(true);
  final ValueNotifier<bool> semanticSearchEnabled = ValueNotifier<bool>(true);
  final ValueNotifier<int> semanticSearchLimit = ValueNotifier<int>(12);
  final ValueNotifier<bool> defaultSpeakerOn = ValueNotifier<bool>(false);
  final ValueNotifier<int> ringTimeoutSeconds = ValueNotifier<int>(45);
  final ValueNotifier<String> callQualityMode =
      ValueNotifier<String>('balanced');
  final ValueNotifier<String> homeBackground = ValueNotifier<String>('');
  final ValueNotifier<String> liveBackground = ValueNotifier<String>('');
  final ValueNotifier<Map<String, String>> chatBackgrounds =
      ValueNotifier<Map<String, String>>({});
  final ValueNotifier<Map<String, int>> vanishTimers =
      ValueNotifier<Map<String, int>>({});
  final ValueNotifier<Set<String>> pinnedChatIds =
      ValueNotifier<Set<String>>({});
  final ValueNotifier<Set<String>> mutedChatIds =
      ValueNotifier<Set<String>>({});

  void loadFromCache() {
    final themeBox = Hive.box(AppConstants.hiveBoxTheme);
    isDark.value = (themeBox.get('isDark') as bool?) ?? true;
    amoledMode.value = (themeBox.get('amoledMode') as bool?) ?? false;
    soundEnabled.value = (themeBox.get('soundEnabled') as bool?) ?? true;
    readReceiptsEnabled.value =
        (themeBox.get('readReceiptsEnabled') as bool?) ?? true;
    onlineStatusEnabled.value =
        (themeBox.get('onlineStatusEnabled') as bool?) ?? true;
    typingIndicatorsEnabled.value =
        (themeBox.get('typingIndicatorsEnabled') as bool?) ?? true;
    hapticsEnabled.value = (themeBox.get('hapticsEnabled') as bool?) ?? true;
    enterToSend.value = (themeBox.get('enterToSend') as bool?) ?? false;
    autoDownloadMedia.value =
        (themeBox.get('autoDownloadMedia') as bool?) ?? true;
    inAppNotifications.value =
        (themeBox.get('inAppNotifications') as bool?) ?? true;
    notificationPreviewsEnabled.value =
        (themeBox.get('notificationPreviewsEnabled') as bool?) ?? true;
    swipeToReplyEnabled.value =
        (themeBox.get('swipeToReplyEnabled') as bool?) ?? true;
    imageQuality.value = (themeBox.get('imageQuality') as int?) ?? 35;
    aiContextEnabled.value =
        (themeBox.get('aiContextEnabled') as bool?) ?? true;
    aiContextDepth.value = (themeBox.get('aiContextDepth') as int?) ?? 8;
    aiAutoReplyImages.value =
        (themeBox.get('aiAutoReplyImages') as bool?) ?? true;
    semanticSearchEnabled.value =
        (themeBox.get('semanticSearchEnabled') as bool?) ?? true;
    semanticSearchLimit.value =
        (themeBox.get('semanticSearchLimit') as int?) ?? 12;
    defaultSpeakerOn.value =
        (themeBox.get('defaultSpeakerOn') as bool?) ?? false;
    showOnlineStrip.value =
        (themeBox.get('showOnlineStrip') as bool?) ?? false;
    showHomeNotes.value = (themeBox.get('showHomeNotes') as bool?) ?? false;
    smartBubbleGrouping.value =
        (themeBox.get('smartBubbleGrouping') as bool?) ?? false;
    ringTimeoutSeconds.value =
        (themeBox.get('ringTimeoutSeconds') as int?) ?? 45;
    callQualityMode.value =
        (themeBox.get('callQualityMode') as String?) ?? 'balanced';
    homeBackground.value = (themeBox.get('homeBackground') as String?) ?? '';
    liveBackground.value = (themeBox.get('liveBackground') as String?) ?? '';
    final rawChatBgs = themeBox.get('chatBackgrounds');
    if (rawChatBgs is Map) {
      chatBackgrounds.value = rawChatBgs.map(
        (k, v) => MapEntry(k.toString(), v.toString()),
      );
    }
    final rawVanish = themeBox.get('vanishTimers');
    if (rawVanish is Map) {
      vanishTimers.value = rawVanish.map(
        (k, v) => MapEntry(k.toString(), (v as num?)?.toInt() ?? 0),
      );
    }
    final rawPinned = themeBox.get('pinnedChats');
    if (rawPinned is List) {
      pinnedChatIds.value = rawPinned.map((e) => e.toString()).toSet();
    }
    final rawMuted = themeBox.get('mutedChats');
    if (rawMuted is List) {
      mutedChatIds.value = rawMuted.map((e) => e.toString()).toSet();
    }

    final apiBox = Hive.box(AppConstants.hiveBoxApiKeys);
    final rawKeys = apiBox.get('keys');
    if (rawKeys is List) {
      apiKeys.value = rawKeys.map((e) => e.toString()).toList();
    }

    final cacheBox = Hive.box(AppConstants.hiveBoxCache);
    final rawContacts = cacheBox.get('all_contacts');
    if (rawContacts is Map) {
      contacts.value = Map<String, dynamic>.from(rawContacts);
    }
    AvatarCacheService.instance.loadFromCache();
    ChatImageCacheService.instance.loadFromCache();

    final msgBox = Hive.box(AppConstants.hiveBoxMessages);
    if (msgBox.isNotEmpty) {
      final rawMap = msgBox.toMap();
      final chats = <String, dynamic>{};
      if (rawMap.containsKey('chats') && rawMap['chats'] is Map) {
        final legacy = rawMap['chats'] as Map;
        for (final entry in legacy.entries) {
          if (entry.value is Map) {
            chats[entry.key.toString()] = _normalizeChatMap(
              entry.key.toString(),
              Map<String, dynamic>.from(entry.value as Map),
            );
          }
        }
      } else {
        for (final entry in rawMap.entries) {
          if (entry.value is Map) {
            chats[entry.key.toString()] = _normalizeChatMap(
              entry.key.toString(),
              Map<String, dynamic>.from(entry.value as Map),
            );
          }
        }
      }
      allChats.value = {'chats': chats};
    }
    _loadPendingDeletesFromOutbox();
  }

  void _loadPendingDeletesFromOutbox() {
    if (!Hive.isBoxOpen(AppConstants.hiveBoxOutbox)) return;
    final outbox = Hive.box(AppConstants.hiveBoxOutbox);
    for (final raw in outbox.values) {
      if (raw is! Map) continue;
      final kind = raw['kind']?.toString() ?? '';
      final chatId = raw['chat_id']?.toString() ?? '';
      if (chatId.isEmpty) continue;
      if (kind == 'delete_msg' || kind == 'delete_msg_for_me') {
        final cid = raw['convo_id'];
        if (cid != null) _pendingDeletedKeys.add('$chatId::$cid');
      } else if (kind == 'delete_msgs_batch' ||
          kind == 'delete_msgs_for_me_batch') {
        final ids = raw['convo_ids'];
        if (ids is List) {
          for (final cid in ids) {
            if (cid != null) _pendingDeletedKeys.add('$chatId::$cid');
          }
        }
      }
    }
  }

  bool isPendingDelete(String chatId, dynamic convoId) {
    if (convoId == null) return false;
    return _pendingDeletedKeys.contains('$chatId::$convoId');
  }

  void markPendingDeletes(String chatId, List<dynamic> convoIds) {
    for (final cid in convoIds) {
      if (cid != null) {
        _pendingDeletedKeys.add('$chatId::$cid');
      }
    }
    removeMessages(chatId, convoIds);
  }

  void clearPendingDeletes(String chatId, List<dynamic> convoIds) {
    for (final cid in convoIds) {
      if (cid != null) {
        _pendingDeletedKeys.remove('$chatId::$cid');
      }
    }
  }

  Map<String, dynamic> _normalizeChatMap(
    String chatId,
    Map<String, dynamic> raw,
  ) {
    final rawMsgs = raw['messages'];
    final messages = rawMsgs is List
        ? rawMsgs
              .whereType<Map>()
              .map((m) => Map<String, dynamic>.from(m))
              .toList()
        : <Map<String, dynamic>>[];
    return {
      'chat_id': chatId,
      'message_count': messages.length,
      'messages': messages,
    };
  }

  void setThemeDark(bool dark) {
    isDark.value = dark;
    Hive.box(AppConstants.hiveBoxTheme).put('isDark', dark);
  }

  void setAmoledMode(bool value) {
    amoledMode.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('amoledMode', value);
    if (value && !isDark.value) {
      setThemeDark(true);
    }
  }

  void toggleTheme() {
    setThemeDark(!isDark.value);
  }

  void setSoundEnabled(bool value) {
    soundEnabled.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('soundEnabled', value);
  }

  void setReadReceiptsEnabled(bool value) {
    readReceiptsEnabled.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('readReceiptsEnabled', value);
  }

  void setOnlineStatusEnabled(bool value) {
    onlineStatusEnabled.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('onlineStatusEnabled', value);
  }

  void setTypingIndicatorsEnabled(bool value) {
    typingIndicatorsEnabled.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('typingIndicatorsEnabled', value);
  }

  void setHapticsEnabled(bool value) {
    hapticsEnabled.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('hapticsEnabled', value);
  }

  void setEnterToSend(bool value) {
    enterToSend.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('enterToSend', value);
  }

  void setAutoDownloadMedia(bool value) {
    autoDownloadMedia.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('autoDownloadMedia', value);
  }

  void setInAppNotifications(bool value) {
    inAppNotifications.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('inAppNotifications', value);
  }

  void setNotificationPreviewsEnabled(bool value) {
    notificationPreviewsEnabled.value = value;
    Hive.box(AppConstants.hiveBoxTheme)
        .put('notificationPreviewsEnabled', value);
  }

  void setSwipeToReplyEnabled(bool value) {
    swipeToReplyEnabled.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('swipeToReplyEnabled', value);
  }

  void setImageQuality(int quality) {
    imageQuality.value = quality;
    Hive.box(AppConstants.hiveBoxTheme).put('imageQuality', quality);
  }

  void setAiContextEnabled(bool value) {
    aiContextEnabled.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('aiContextEnabled', value);
  }

  void setAiContextDepth(int value) {
    aiContextDepth.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('aiContextDepth', value);
  }

  void setAiAutoReplyImages(bool value) {
    aiAutoReplyImages.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('aiAutoReplyImages', value);
  }

  void setSemanticSearchEnabled(bool value) {
    semanticSearchEnabled.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('semanticSearchEnabled', value);
  }

  void setSemanticSearchLimit(int value) {
    semanticSearchLimit.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('semanticSearchLimit', value);
  }

  void setShowOnlineStrip(bool value) {
    showOnlineStrip.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('showOnlineStrip', value);
  }

  void setShowHomeNotes(bool value) {
    showHomeNotes.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('showHomeNotes', value);
  }

  void setSmartBubbleGrouping(bool value) {
    smartBubbleGrouping.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('smartBubbleGrouping', value);
  }

  void setDefaultSpeakerOn(bool value) {
    defaultSpeakerOn.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('defaultSpeakerOn', value);
  }

  void setRingTimeoutSeconds(int value) {
    ringTimeoutSeconds.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('ringTimeoutSeconds', value);
  }

  void setCallQualityMode(String value) {
    callQualityMode.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('callQualityMode', value);
  }

  void setHomeBackground(String value) {
    homeBackground.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('homeBackground', value);
  }

  void setLiveBackground(String value) {
    liveBackground.value = value;
    Hive.box(AppConstants.hiveBoxTheme).put('liveBackground', value);
  }

  void setChatBackground(String chatId, String value) {
    final next = Map<String, String>.from(chatBackgrounds.value);
    if (value.isEmpty) {
      next.remove(chatId);
    } else {
      next[chatId] = value;
    }
    chatBackgrounds.value = next;
    Hive.box(AppConstants.hiveBoxTheme).put('chatBackgrounds', next);
  }

  void setDefaultChatBackground(String value) =>
      setChatBackground('__default__', value);

  String getDefaultChatBackground() =>
      chatBackgrounds.value['__default__'] ?? '';

  String getEffectiveChatBackground(String chatId) {
    final map = chatBackgrounds.value;
    final perChat = map[chatId];
    if (perChat != null && perChat.isNotEmpty) return perChat;
    return map['__default__'] ?? '';
  }

  String getEffectiveLiveBackground(String chatId) {
    if (liveBackground.value.isNotEmpty) return liveBackground.value;
    return getEffectiveChatBackground(chatId);
  }

  int getVanishSeconds(String chatId) => vanishTimers.value[chatId] ?? 0;

  void setVanishSeconds(String chatId, int seconds) {
    final next = Map<String, int>.from(vanishTimers.value);
    if (seconds <= 0) {
      next.remove(chatId);
    } else {
      next[chatId] = seconds;
    }
    vanishTimers.value = next;
    Hive.box(AppConstants.hiveBoxTheme).put('vanishTimers', next);
  }

  bool isChatPinned(String chatId) => pinnedChatIds.value.contains(chatId);
  bool isChatMuted(String chatId) => mutedChatIds.value.contains(chatId);

  void togglePinChat(String chatId) {
    final next = Set<String>.from(pinnedChatIds.value);
    if (!next.add(chatId)) next.remove(chatId);
    pinnedChatIds.value = next;
    Hive.box(AppConstants.hiveBoxTheme).put('pinnedChats', next.toList());
  }

  void toggleMuteChat(String chatId) {
    final next = Set<String>.from(mutedChatIds.value);
    if (!next.add(chatId)) next.remove(chatId);
    mutedChatIds.value = next;
    Hive.box(AppConstants.hiveBoxTheme).put('mutedChats', next.toList());
  }

  void setChatTyping(String chatId, String? userId) {
    if (chatId.isEmpty) return;
    _typingExpiryTimers[chatId]?.cancel();
    final next = Map<String, String>.from(typingChats.value);
    if (userId != null && userId.isNotEmpty) {
      next[chatId] = userId;
      _typingExpiryTimers[chatId] = Timer(const Duration(seconds: 4), () {
        final expired = Map<String, String>.from(typingChats.value);
        expired.remove(chatId);
        typingChats.value = expired;
        _typingExpiryTimers.remove(chatId);
      });
    } else {
      next.remove(chatId);
      _typingExpiryTimers.remove(chatId);
    }
    typingChats.value = next;
  }

  void updateContacts(Map<String, dynamic> data) {
    contacts.value = data;
    Hive.box(AppConstants.hiveBoxCache).put('all_contacts', data);
    unawaited(AvatarCacheService.instance.cacheContactsAvatars(data));
  }

  /// Merges server-fetched chats with local state without wiping newer local
  /// or optimistic messages.
  void mergeAllChats(Map<String, dynamic> formattedChats) {
    final incomingChats = formattedChats['chats'];
    if (incomingChats is! Map) return;

    final currentChats = Map<String, dynamic>.from(
      (allChats.value['chats'] as Map?) ?? {},
    );
    final box = Hive.box(AppConstants.hiveBoxMessages);

    for (final entry in incomingChats.entries) {
      final chatId = entry.key.toString();
      if (entry.value is! Map) continue;
      final incomingChat = Map<String, dynamic>.from(entry.value as Map);
      final merged = _mergeChatMessages(
        chatId,
        currentChats[chatId] is Map
            ? Map<String, dynamic>.from(currentChats[chatId] as Map)
            : null,
        incomingChat,
      );
      currentChats[chatId] = merged;
      box.put(chatId, merged);
    }

    allChats.value = {'chats': currentChats};
    unawaited(ChatImageCacheService.instance.cacheAllChatsImages(currentChats));
  }

  /// Merges fetched messages for a single chat into local cache without
  /// clobbering newer realtime or pending optimistic messages.
  void mergeSingleChat(String chatId, Map<String, dynamic> incomingChat) {
    final currentChats = Map<String, dynamic>.from(
      (allChats.value['chats'] as Map?) ?? {},
    );
    final existing = currentChats[chatId] is Map
        ? Map<String, dynamic>.from(currentChats[chatId] as Map)
        : null;
    final merged = _mergeChatMessages(chatId, existing, incomingChat);
    currentChats[chatId] = merged;
    allChats.value = {'chats': currentChats};
    Hive.box(AppConstants.hiveBoxMessages).put(chatId, merged);
    unawaited(ChatImageCacheService.instance.cacheChatImages(merged));
  }

  Map<String, dynamic> _mergeChatMessages(
    String chatId,
    Map<String, dynamic>? existing,
    Map<String, dynamic> incoming,
  ) {
    final incomingList = (incoming['messages'] as List?)
            ?.whereType<Map>()
            .map((m) => Map<String, dynamic>.from(m))
            .toList() ??
        <Map<String, dynamic>>[];

    if (existing == null) {
      return {
        'chat_id': chatId,
        'message_count': incomingList.length,
        'messages': incomingList,
      };
    }

    final existingList = (existing['messages'] as List?)
            ?.whereType<Map>()
            .map((m) => Map<String, dynamic>.from(m))
            .toList() ??
        <Map<String, dynamic>>[];

    final byConvoId = <dynamic, Map<String, dynamic>>{};
    for (final m in existingList) {
      final cid = m['conversation_id'];
      if (cid != null && !isPendingDelete(chatId, cid)) {
        byConvoId[cid] = m;
      }
    }

    // Server rows update/insert by conversation_id
    for (final m in incomingList) {
      final cid = m['conversation_id'];
      if (cid != null && !isPendingDelete(chatId, cid)) {
        byConvoId[cid] = m;
      }
    }

    // Preserve any still-pending optimistic ('temp') messages not yet confirmed
    final pendingTemps = existingList.where((m) {
      if (m['type'] != 'temp') return false;
      final msgText = m['msg']?.toString() ?? '';
      final alreadyConfirmed = incomingList.any(
        (srv) => srv['user_sent'] == 'yes' && srv['msg']?.toString() == msgText,
      );
      return !alreadyConfirmed;
    }).toList();

    final merged = byConvoId.values.toList()
      ..sort((a, b) {
        final t1 = DateTime.tryParse(a['timestamp']?.toString() ?? '');
        final t2 = DateTime.tryParse(b['timestamp']?.toString() ?? '');
        if (t1 != null && t2 != null) {
          final cmp = t1.compareTo(t2);
          if (cmp != 0) return cmp;
        }
        final id1 = (a['conversation_id'] as num?)?.toInt() ?? 0;
        final id2 = (b['conversation_id'] as num?)?.toInt() ?? 0;
        return id1.compareTo(id2);
      });

    merged.addAll(pendingTemps);

    return {
      'chat_id': chatId,
      'message_count': merged.length,
      'messages': merged,
    };
  }

  /// Updates the `msg` field of a pending `temp` message so that an incoming
  /// Realtime INSERT matches and replaces it in-place before the API call returns.
  void updateTempMessageMsg(String chatId, String localId, String msg) {
    final currentChats = Map<String, dynamic>.from(
      (allChats.value['chats'] as Map?) ?? {},
    );
    final existing = currentChats[chatId];
    if (existing is! Map) return;
    final messages = (existing['messages'] as List?)
            ?.whereType<Map>()
            .map((m) => Map<String, dynamic>.from(m))
            .toList() ??
        <Map<String, dynamic>>[];
    final idx = messages.indexWhere((m) => m['local_id'] == localId);
    if (idx == -1) return;
    messages[idx]['msg'] = msg;
    currentChats[chatId] = {
      ...Map<String, dynamic>.from(existing),
      'messages': messages,
    };
    allChats.value = {'chats': currentChats};
    unawaited(ChatImageCacheService.instance.cacheAllChatsImages(currentChats));
  }

  /// Appends a single new message (optimistic or realtime INSERT) to [chatId]
  /// without overwriting existing messages.
  void appendMessage(
    String chatId,
    Map<String, dynamic> message, {
    String? replaceLocalId,
  }) {
    final currentChats = Map<String, dynamic>.from(
      (allChats.value['chats'] as Map?) ?? {},
    );
    final existing = currentChats[chatId] is Map
        ? Map<String, dynamic>.from(currentChats[chatId] as Map)
        : <String, dynamic>{'chat_id': chatId, 'messages': <dynamic>[]};

    final messages = (existing['messages'] as List?)
            ?.whereType<Map>()
            .map((m) => Map<String, dynamic>.from(m))
            .toList() ??
        <Map<String, dynamic>>[];

    final convoId = message['conversation_id'];
    if (convoId != null && isPendingDelete(chatId, convoId)) {
      return;
    }
    if (convoId != null) {
      final dupIndex = messages.indexWhere(
        (m) => m['conversation_id'] == convoId,
      );
      if (dupIndex != -1) {
        messages[dupIndex] = message;
        if (replaceLocalId != null && replaceLocalId.isNotEmpty) {
          messages.removeWhere((m) => m['local_id'] == replaceLocalId);
        }
      } else {
        int tempIndex = -1;
        if (replaceLocalId != null && replaceLocalId.isNotEmpty) {
          tempIndex = messages.indexWhere(
            (m) => m['local_id'] == replaceLocalId,
          );
        }
        if (tempIndex == -1) {
          tempIndex = messages.indexWhere(
            (m) =>
                m['type'] == 'temp' &&
                m['user_sent'] == 'yes' &&
                m['msg']?.toString() == message['msg']?.toString(),
          );
        }
        if (tempIndex != -1) {
          messages[tempIndex] = message;
        } else {
          messages.add(message);
        }
      }
    } else {
      messages.add(message);
    }

    final updatedChat = {
      'chat_id': chatId,
      'message_count': messages.length,
      'messages': messages,
    };
    currentChats[chatId] = updatedChat;
    allChats.value = {'chats': currentChats};
    Hive.box(AppConstants.hiveBoxMessages).put(chatId, updatedChat);
    if (message['user_sent'] == 'yes' && message['type'] != 'temp') {
      ScheduledMessageService.instance.markDelivered(
        chatId: chatId,
        msg: message['msg']?.toString() ?? '',
      );
    }
    unawaited(ChatImageCacheService.instance.cacheMessageImage(message));
  }

  /// Updates an existing message in-place (e.g. read receipt `msg_seen`).
  void updateMessage(String chatId, Map<String, dynamic> message) {
    final convoId = message['conversation_id'];
    if (convoId == null) return;

    final currentChats = Map<String, dynamic>.from(
      (allChats.value['chats'] as Map?) ?? {},
    );
    final existing = currentChats[chatId];
    if (existing is! Map) return;

    final messages = (existing['messages'] as List?)
            ?.whereType<Map>()
            .map((m) => Map<String, dynamic>.from(m))
            .toList() ??
        <Map<String, dynamic>>[];

    final idx = messages.indexWhere((m) => m['conversation_id'] == convoId);
    if (idx == -1) return;

    messages[idx] = message;
    final updatedChat = {
      'chat_id': chatId,
      'message_count': messages.length,
      'messages': messages,
    };
    currentChats[chatId] = updatedChat;
    allChats.value = {'chats': currentChats};
    Hive.box(AppConstants.hiveBoxMessages).put(chatId, updatedChat);
    if (message['user_sent'] == 'yes' && message['type'] != 'temp') {
      ScheduledMessageService.instance.markDelivered(
        chatId: chatId,
        msg: message['msg']?.toString() ?? '',
      );
    }
    unawaited(ChatImageCacheService.instance.cacheMessageImage(message));
  }

  /// Removes multiple messages by [convoIds] from [chatId] in a single write.
  void removeMessages(String chatId, List<dynamic> convoIds) {
    if (convoIds.isEmpty) return;
    final idSet =
        convoIds.where((id) => id != null).map((e) => e.toString()).toSet();
    if (idSet.isEmpty) return;

    final currentChats = Map<String, dynamic>.from(
      (allChats.value['chats'] as Map?) ?? {},
    );
    final existing = currentChats[chatId];
    if (existing is! Map) return;

    final messages = (existing['messages'] as List?)
            ?.whereType<Map>()
            .map((m) => Map<String, dynamic>.from(m))
            .where((m) => !idSet.contains(m['conversation_id']?.toString()))
            .toList() ??
        <Map<String, dynamic>>[];

    final updatedChat = {
      'chat_id': chatId,
      'message_count': messages.length,
      'messages': messages,
    };
    currentChats[chatId] = updatedChat;
    allChats.value = {'chats': currentChats};
    Hive.box(AppConstants.hiveBoxMessages).put(chatId, updatedChat);
  }

  /// Removes a single message by [convoId] from [chatId] locally and in Hive.
  void removeMessage(String chatId, dynamic convoId) {
    if (convoId == null) return;
    final currentChats = Map<String, dynamic>.from(
      (allChats.value['chats'] as Map?) ?? {},
    );
    final existing = currentChats[chatId];
    if (existing is! Map) return;

    final messages = (existing['messages'] as List?)
            ?.whereType<Map>()
            .map((m) => Map<String, dynamic>.from(m))
            .toList() ??
        <Map<String, dynamic>>[];

    final beforeLen = messages.length;
    messages.removeWhere((m) => m['conversation_id'] == convoId);
    if (messages.length == beforeLen) return;

    final updatedChat = {
      'chat_id': chatId,
      'message_count': messages.length,
      'messages': messages,
    };
    currentChats[chatId] = updatedChat;
    allChats.value = {'chats': currentChats};
    Hive.box(AppConstants.hiveBoxMessages).put(chatId, updatedChat);
  }

  void clearChatLocally(String chatId) {
    final currentChats = Map<String, dynamic>.from(
      (allChats.value['chats'] as Map?) ?? {},
    );
    final emptyChat = {
      'chat_id': chatId,
      'message_count': 0,
      'messages': <Map<String, dynamic>>[],
    };
    currentChats[chatId] = emptyChat;
    allChats.value = {'chats': currentChats};
    Hive.box(AppConstants.hiveBoxMessages).put(chatId, emptyChat);
    updateContactLastMsgLocally(chatId, '');
  }

  void updateContactLastMsgLocally(String chatId, String lastMsg) {
    final list = contacts.value['contacts'];
    if (list is! List) return;
    final updated = list.map((item) {
      if (item is Map && item['chat_id'] == chatId) {
        final copy = Map<String, dynamic>.from(item);
        copy['last_msg'] = lastMsg;
        return copy;
      }
      return item;
    }).toList();
    updateContacts({'contact_count': updated.length, 'contacts': updated});
  }

  void removeContactLocally(String chatIdOrId) {
    final list = contacts.value['contacts'];
    if (list is! List) return;
    final updated = list
        .where((item) =>
            item is Map &&
            item['chat_id'] != chatIdOrId &&
            item['id'] != chatIdOrId)
        .toList();
    updateContacts({'contact_count': updated.length, 'contacts': updated});
    clearChatLocally(chatIdOrId);
  }

  void setUserPresenceLocally(String userId, bool isOnline) {
    if (userId.isEmpty) return;
    if (onlineUsers.value[userId] == isOnline) return;
    final next = Map<String, bool>.from(onlineUsers.value);
    next[userId] = isOnline;
    onlineUsers.value = next;
  }

  void mergeOnlineUsers(Map<String, bool> updates) {
    if (updates.isEmpty) return;
    final next = Map<String, bool>.from(onlineUsers.value)..addAll(updates);
    onlineUsers.value = next;
  }

  void markMessageSeenLocally(
    String chatId,
    dynamic convoId,
    String userEmail,
  ) {
    if (convoId == null || userEmail.isEmpty) return;
    final currentChats = Map<String, dynamic>.from(
      (allChats.value['chats'] as Map?) ?? {},
    );
    final chat = currentChats[chatId];
    if (chat is! Map || chat['messages'] is! List) return;

    final msgs = (chat['messages'] as List)
        .whereType<Map>()
        .map((m) => Map<String, dynamic>.from(m))
        .toList();
    final idx = msgs.indexWhere((m) => m['conversation_id'] == convoId);
    if (idx == -1) return;

    final seenMap = MessageParser.decodeSeenMap(msgs[idx]['msg_seen']);
    if (seenMap[userEmail] == true) return;
    seenMap[userEmail] = true;
    msgs[idx]['msg_seen'] = seenMap;

    final updatedChat = {
      'chat_id': chatId,
      'message_count': msgs.length,
      'messages': msgs,
    };
    currentChats[chatId] = updatedChat;
    allChats.value = {'chats': currentChats};
    Hive.box(AppConstants.hiveBoxMessages).put(chatId, updatedChat);
  }

  void markChatSeenLocally(String chatId, String userEmail) {
    bool changed = false;
    final currentChats = Map<String, dynamic>.from(
      (allChats.value['chats'] as Map?) ?? {},
    );
    final chat = currentChats[chatId];
    if (chat is Map && chat['messages'] is List) {
      final msgs = (chat['messages'] as List)
          .whereType<Map>()
          .map((m) => Map<String, dynamic>.from(m))
          .toList();
      for (final msg in msgs) {
        final seenMap = MessageParser.decodeSeenMap(msg['msg_seen']);
        if (seenMap[userEmail] == false) {
          seenMap[userEmail] = true;
          msg['msg_seen'] = seenMap;
          changed = true;
        }
      }
      if (changed) {
        final updatedChat = {
          'chat_id': chatId,
          'message_count': msgs.length,
          'messages': msgs,
        };
        currentChats[chatId] = updatedChat;
        allChats.value = {'chats': currentChats};
        Hive.box(AppConstants.hiveBoxMessages).put(chatId, updatedChat);
      }
    }

    // Also mark contact tile's last-message seen locally so Home updates in 0ms
    final rawContacts = contacts.value['contacts'];
    if (rawContacts is List) {
      bool contactChanged = false;
      final updatedContacts = rawContacts.map((item) {
        if (item is Map && item['chat_id']?.toString() == chatId) {
          final seenMap = MessageParser.decodeSeenMap(item['msg_seen']);
          if (seenMap[userEmail] == false) {
            seenMap[userEmail] = true;
            contactChanged = true;
            return {
              ...Map<String, dynamic>.from(item),
              'msg_seen': seenMap,
            };
          }
        }
        return item;
      }).toList();
      if (contactChanged) {
        final nextContacts = {
          ...contacts.value,
          'contacts': updatedContacts,
        };
        contacts.value = nextContacts;
        Hive.box(AppConstants.hiveBoxCache).put('all_contacts', nextContacts);
      }
    }
  }

  List<Map<String, dynamic>> getChatMessages(String chatId) {
    final chats = allChats.value['chats'];
    if (chats is! Map) return const [];
    final chat = chats[chatId];
    if (chat is! Map) return const [];
    final msgs = chat['messages'];
    if (msgs is! List) return const [];
    return msgs
        .whereType<Map>()
        .map((m) => Map<String, dynamic>.from(m))
        .toList();
  }

  String? getLastTimestamp(String chatId) {
    final msgs = getChatMessages(chatId);
    for (int i = msgs.length - 1; i >= 0; i--) {
      if (msgs[i]['type'] == 'temp') continue;
      final ts = msgs[i]['timestamp']?.toString();
      if (ts != null && ts.isNotEmpty) return ts;
    }
    return null;
  }

  void updateApiKeys(List<String> keys) {
    apiKeys.value = keys;
    Hive.box(AppConstants.hiveBoxApiKeys).put('keys', keys);
  }

  void clearUserSessionCache() {
    contacts.value = <String, dynamic>{};
    allChats.value = <String, dynamic>{'chats': <String, dynamic>{}};
    onlineUsers.value = <String, bool>{};
    Hive.box(AppConstants.hiveBoxCache).delete('all_contacts');
    Hive.box(AppConstants.hiveBoxMessages).clear();
    Hive.box(AppConstants.hiveBoxOutbox).clear();
  }

  Map<String, dynamic>? findContactById(String id) {
    final list = contacts.value['contacts'];
    if (list is! List) return null;
    for (final item in list) {
      if (item is Map && (item['id'] == id || item['chat_id'] == id)) {
        return Map<String, dynamic>.from(item);
      }
    }
    return null;
  }

  Map<String, dynamic>? findContactByChatId(String chatId) {
    final list = contacts.value['contacts'];
    if (list is! List) return null;
    for (final item in list) {
      if (item is Map && item['chat_id'] == chatId) {
        return Map<String, dynamic>.from(item);
      }
    }
    return null;
  }
}
