import 'dart:async';
import 'dart:convert';
import 'dart:math';

import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:firebase_auth/firebase_auth.dart';
import 'package:firebase_messaging/firebase_messaging.dart';
import 'package:flutter/foundation.dart';
import 'package:intl/intl.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

final chatApi = SupabaseChatApi(
  notificationServerUrl: AppConstants.notificationServerUrl,
);

class SupabaseChatApi {
  final String notificationServerUrl;

  SupabaseChatApi({required this.notificationServerUrl});

  SupabaseClient get _db => Supabase.instance.client;

  static const _deviceIdPrefKey = 'aera_device_id';
  String? _cachedDeviceId;
  bool? _lastWrittenOnline;
  int _lastPresenceWriteMs = 0;
  int _lastSeenWriteMs = 0;

  Future<String> _getOrCreateDeviceId() async {
    if (_cachedDeviceId != null && _cachedDeviceId!.isNotEmpty) {
      return _cachedDeviceId!;
    }
    final prefs = await SharedPreferences.getInstance();
    var id = prefs.getString(_deviceIdPrefKey);
    if (id == null || id.isEmpty) {
      final rng = Random.secure();
      final bytes = List<int>.generate(12, (_) => rng.nextInt(256));
      final hex = bytes.map((b) => b.toRadixString(16).padLeft(2, '0')).join();
      id = 'dev_${DateTime.now().millisecondsSinceEpoch}_$hex';
      await prefs.setString(_deviceIdPrefKey, id);
    }
    _cachedDeviceId = id;
    return id;
  }

  Future<void> _upsertDeviceFcmToken(String email, String fcmToken) async {
    if (fcmToken.isEmpty) return;
    try {
      final deviceId = await _getOrCreateDeviceId();
      await _db
          .from('user_fcm_tokens')
          .delete()
          .eq('user_id', email)
          .eq('fcm_token', fcmToken)
          .neq('device_id', deviceId);
      await _db.from('user_fcm_tokens').upsert(
        {
          'user_id': email,
          'device_id': deviceId,
          'fcm_token': fcmToken,
          'updated_at': DateTime.now().toUtc().toIso8601String(),
        },
        onConflict: 'user_id,device_id',
      );
    } catch (_) {}
  }

  Future<void> removeCurrentDeviceFcmToken() async {
    if (kIsWeb) return;
    final email = FirebaseAuth.instance.currentUser?.email;
    if (email == null || email.isEmpty) return;
    try {
      final deviceId = await _getOrCreateDeviceId();
      await _db
          .from('user_fcm_tokens')
          .delete()
          .eq('user_id', email)
          .eq('device_id', deviceId);
    } catch (_) {}
  }

  String _istNow() =>
      DateFormat('yyyy-MM-dd \n HH:mm:ss').format(DateTime.now());

  /// No-op: Gemini API keys are kept strictly server-side on the Vercel backend
  /// and are never fetched to client devices. Clears any legacy cached keys.
  Future<void> fetchApiKeys() async {
    try {
      if (AppState.instance.apiKeys.value.isNotEmpty) {
        AppState.instance.updateApiKeys(const []);
      }
    } catch (_) {}
  }

  Future<void> saveUser(String bio) async {
    final user = FirebaseAuth.instance.currentUser;
    if (user == null || user.email == null) {
      throw Exception('User not logged in');
    }
    String? fcmToken;
    if (!kIsWeb) {
      try {
        fcmToken = await FirebaseMessaging.instance.getToken();
      } catch (_) {}
    }
    final Map<String, dynamic> data = {
      'user_id': user.email,
      'name': user.displayName,
      'bio': bio,
      'profile_pic': user.photoURL,
      'phone_no': user.phoneNumber,
      'last_seen': _istNow(),
    };
    final existing = await _db
        .from('users')
        .select('user_id')
        .eq('user_id', user.email!)
        .maybeSingle();
    if (existing != null) {
      if (fcmToken != null && fcmToken.isNotEmpty) {
        data['fcm_token'] = fcmToken;
      }
      await _db.from('users').update(data).eq('user_id', user.email!);
    } else {
      data['fcm_token'] = fcmToken ?? '';
      await _db.from('users').insert(data);
    }
    if (fcmToken != null && fcmToken.isNotEmpty) {
      await _upsertDeviceFcmToken(user.email!, fcmToken);
    }
  }

  Future<void> saveFcmToken() async {
    if (kIsWeb) return;
    final user = FirebaseAuth.instance.currentUser;
    if (user == null || user.email == null) return;
    try {
      final fcm = await FirebaseMessaging.instance.getToken();
      if (fcm == null || fcm.isEmpty) return;
      final existing = await _db
          .from('users')
          .select('user_id')
          .eq('user_id', user.email!)
          .maybeSingle();
      if (existing != null) {
        await _db
            .from('users')
            .update({'fcm_token': fcm})
            .eq('user_id', user.email!);
      }
      await _upsertDeviceFcmToken(user.email!, fcm);
    } catch (_) {}
  }

  Future<void> subscribeGroups() async {
    if (kIsWeb) return;
    final email = FirebaseAuth.instance.currentUser?.email;
    if (email == null || email.isEmpty) return;
    try {
      final ids = await _db
          .from('user_contacts')
          .select('chat_id')
          .or('members.cs.{$email}');

      for (final row in ids) {
        final cid = row['chat_id']?.toString() ?? '';
        if (cid.isNotEmpty && !cid.contains('@')) {
          await FirebaseMessaging.instance.subscribeToTopic(cid);
        }
      }
    } catch (_) {}
  }

  Future<Map<String, dynamic>?> getUser(String userId) async {
    return _db.from('users').select().eq('user_id', userId).maybeSingle();
  }

  Future<Map<String, dynamic>> getAllUsers() async {
    final rows = await _db
        .from('users')
        .select(
          'id,user_id,name,bio,fcm_token,phone_no,profile_pic,last_seen,updated_at',
        );
    return {'count': rows.length, 'users': rows};
  }

  Future<Map<String, dynamic>> getUsers({int page = 0, int limit = 20}) async {
    final from = page * limit;
    final to = from + limit - 1;
    final rows = await _db
        .from('users')
        .select(
          'id,user_id,name,bio,fcm_token,phone_no,profile_pic,last_seen,updated_at',
        )
        .range(from, to);
    return {'count': rows.length, 'users': rows};
  }

  Future<void> updateLastSeen(String userId) async {
    if (userId.isEmpty) return;
    final nowMs = DateTime.now().millisecondsSinceEpoch;
    if (nowMs - _lastSeenWriteMs < 45000) return;
    _lastSeenWriteMs = nowMs;
    try {
      await _db
          .from('users')
          .update({'last_seen': _istNow()})
          .eq('user_id', userId);
    } catch (_) {}
  }

  Future<void> updateLastMsg(String chatId, String msg) async {
    try {
      await _db
          .from('user_contacts')
          .update({
            'last_msg': msg,
            'last_msg_time': DateTime.now().toUtc().toIso8601String(),
          })
          .eq('chat_id', chatId);
    } catch (_) {}
  }

  Future<String?> getLastSeen(String userId) async {
    final r = await _db
        .from('users')
        .select('last_seen')
        .eq('user_id', userId)
        .maybeSingle();
    return r?['last_seen']?.toString();
  }

  Future<void> markLastMsgSeen(String chatId) async {
    if (!AppState.instance.readReceiptsEnabled.value) return;
    final user = FirebaseAuth.instance.currentUser?.email;
    if (user == null) return;
    // Update locally first for instant UI feedback
    AppState.instance.markChatSeenLocally(chatId, user);
    try {
      final data = await _db
          .from('user_contacts')
          .select('msg_seen')
          .eq('chat_id', chatId)
          .maybeSingle();
      if (data == null || data['msg_seen'] == null) return;

      final members = MessageParser.decodeSeenMap(data['msg_seen']);
      if (members[user] == false) {
        members[user] = true;
        await _db
            .from('user_contacts')
            .update({'msg_seen': jsonEncode(members)})
            .eq('chat_id', chatId);
      }
    } catch (_) {}
  }

  Future<void> markMsgSeen(String chatId, dynamic convoId, dynamic raw) async {
    if (!AppState.instance.readReceiptsEnabled.value) return;
    final user = FirebaseAuth.instance.currentUser?.email;
    if (user == null || convoId == null || raw == null) return;
    final members = MessageParser.decodeSeenMap(raw);
    if (members[user] == false) {
      // Update locally first
      AppState.instance.markMessageSeenLocally(chatId, convoId, user);
      members[user] = true;
      try {
        await _db
            .from('messages')
            .update({'msg_seen': jsonEncode(members)})
            .eq('chat_id', chatId)
            .eq('conversation_id', convoId);
      } catch (_) {}
    }
  }

  static bool isPresenceActive(Map<String, dynamic>? row) {
    if (row == null || row['is_online'] != true) return false;
    final rawUpdated = row['updated_at']?.toString();
    if (rawUpdated == null || rawUpdated.isEmpty) return true;
    final updatedAt = DateTime.tryParse(rawUpdated)?.toUtc();
    if (updatedAt == null) return true;
    return DateTime.now().toUtc().difference(updatedAt).inSeconds <= 90;
  }

  Future<Map<String, bool>> getOnlineContacts() async {
    final contacts = AppState.instance.contacts.value['contacts'];
    if (contacts is! List) return {};

    final ids = contacts
        .map((c) => c is Map ? c['id'] : null)
        .where((id) => id != null && id.toString().isNotEmpty)
        .toList();

    if (ids.isEmpty) return {};

    try {
      final users = await _db
          .from('user_presence')
          .select('user_id,is_online,updated_at')
          .inFilter('user_id', ids);

      final Map<String, bool> result = {};
      for (final row in users) {
        final uid = row['user_id']?.toString();
        if (uid != null) {
          result[uid] = isPresenceActive(row);
        }
      }
      AppState.instance.mergeOnlineUsers(result);
      return result;
    } catch (_) {
      return {};
    }
  }

  Future<void> setOnline() async {
    if (!AppState.instance.onlineStatusEnabled.value) {
      await setOffline();
      return;
    }
    final user = FirebaseAuth.instance.currentUser?.email;
    if (user == null) return;
    // Update locally first
    AppState.instance.setUserPresenceLocally(user, true);

    final nowMs = DateTime.now().millisecondsSinceEpoch;
    if (_lastWrittenOnline == true && nowMs - _lastPresenceWriteMs < 45000) {
      return;
    }
    _lastWrittenOnline = true;
    _lastPresenceWriteMs = nowMs;

    try {
      await _db.from('user_presence').upsert({
        'user_id': user,
        'is_online': true,
        'updated_at': DateTime.now().toUtc().toIso8601String(),
      });
    } catch (_) {}
  }

  Future<bool> getUserPresence(String id) async {
    try {
      final status = await _db
          .from('user_presence')
          .select('is_online,updated_at')
          .eq('user_id', id)
          .maybeSingle();
      final active = isPresenceActive(status);
      AppState.instance.setUserPresenceLocally(id, active);
      return active;
    } catch (_) {
      return AppState.instance.onlineUsers.value[id] ?? false;
    }
  }

  Future<void> setOffline() async {
    final user = FirebaseAuth.instance.currentUser?.email;
    if (user == null) return;
    // Update locally first
    AppState.instance.setUserPresenceLocally(user, false);

    final nowMs = DateTime.now().millisecondsSinceEpoch;
    if (_lastWrittenOnline == false && nowMs - _lastPresenceWriteMs < 15000) {
      return;
    }
    _lastWrittenOnline = false;
    _lastPresenceWriteMs = nowMs;

    try {
      await _db
          .from('user_presence')
          .update({
            'is_online': false,
            'updated_at': DateTime.now().toUtc().toIso8601String(),
          })
          .eq('user_id', user);
    } catch (_) {}
  }

  Future<void> setTypingStatus(
    String chatId,
    bool isTyping, {
    String? userId,
  }) async {
    if (userId == null &&
        isTyping &&
        !AppState.instance.typingIndicatorsEnabled.value) {
      return;
    }
    final actor = userId ?? FirebaseAuth.instance.currentUser?.email;
    if (actor == null) return;
    try {
      if (isTyping) {
        await _db.from('typing_status').upsert({
          'chat_id': chatId,
          'user_id': actor,
          'is_typing': true,
          'updated_at': DateTime.now().toUtc().toIso8601String(),
        });
      } else {
        await _db
            .from('typing_status')
            .update({'is_typing': false})
            .eq('chat_id', chatId)
            .eq('user_id', actor);
      }
    } catch (_) {}
  }

  Future<Map<String, dynamic>> addContact(
    String userId,
    String contactId,
  ) async {
    final chatId = MessageParser.buildChatId(userId, contactId);
    final existing = await _db
        .from('user_contacts')
        .select('chat_id, members')
        .or(
          'and(user_1_id.eq.$userId,user_2_id.eq.$contactId),'
          'and(user_1_id.eq.$contactId,user_2_id.eq.$userId)',
        )
        .maybeSingle();

    if (existing != null) {
      return {'status': 'already_exists'};
    }

    final members = <String>[contactId, userId];
    await _db.from('user_contacts').insert({
      'user_1_id': userId,
      'user_2_id': contactId,
      'members': members,
      'chat_id': chatId,
    });

    return {'status': 'contact_added'};
  }

  Future<Map<String, dynamic>> getUserContacts(String userId) async {
    final manualRows = await _db
        .from('user_contacts')
        .select(
          'user_1_id,user_2_id,chat_id,name,members,profile_pic,last_msg,group,last_msg_time,msg_seen',
        )
        .or('user_1_id.eq.$userId,user_2_id.eq.$userId,members.cs.{$userId}')
        .order('last_msg_time', ascending: false);

    final List<Map<String, dynamic>> contactList = [];
    final Set<String> directUserIds = {};

    for (final row in manualRows) {
      final bool isGroup = row['group'] == true;
      final seenMap = MessageParser.decodeSeenMap(row['msg_seen']);
      final bool seen = seenMap[userId] == true;
      final String chatId = row['chat_id']?.toString() ?? '';
      final otherUserId = row['user_1_id'] == userId
          ? row['user_2_id']?.toString()
          : row['user_1_id']?.toString();

      final String contactId = isGroup ? chatId : (otherUserId ?? chatId);
      if (!isGroup && otherUserId != null && otherUserId.isNotEmpty) {
        directUserIds.add(otherUserId);
      }

      contactList.add({
        'id': contactId,
        'chat_id': chatId,
        'name': row['name'],
        'members': row['members'] ?? <dynamic>[],
        'profile_pic': row['profile_pic'],
        'last_msg': row['last_msg'],
        'group': isGroup,
        'last_msg_time': row['last_msg_time'],
        'msg_seen': seen,
      });
    }

    if (contactList.isEmpty) {
      return {'contact_count': 0, 'contacts': <Map<String, dynamic>>[]};
    }

    Map<String, Map<String, dynamic>> userMap = {};
    if (directUserIds.isNotEmpty) {
      final userRows = await _db
          .from('users')
          .select('user_id,name,profile_pic,bio,fcm_token')
          .inFilter('user_id', directUserIds.toList());
      userMap = {
        for (final user in userRows) user['user_id'].toString(): user,
      };
    }

    final List<Map<String, dynamic>> contacts = [];
    for (final u in contactList) {
      final bool isGroup = u['group'] == true;
      final uid = u['id'].toString();
      final userData = userMap[uid];

      contacts.add({
        'id': uid,
        'name': isGroup ? (u['name'] ?? '') : (userData?['name'] ?? ''),
        'profile_pic': isGroup
            ? (u['profile_pic'] ?? AppConstants.defaultAvatarUrl)
            : (userData?['profile_pic'] ?? AppConstants.defaultAvatarUrl),
        'bio': isGroup ? '' : (userData?['bio'] ?? ''),
        'fcm_token': isGroup ? null : userData?['fcm_token'],
        'chat_id': u['chat_id'],
        'msg_seen': u['msg_seen'],
        'members': u['members'],
        'group': isGroup,
        'last_msg': u['last_msg'] ?? '',
        'last_msg_time': u['last_msg_time'] ?? '',
      });
    }

    contacts.sort((a, b) {
      final t1 =
          DateTime.tryParse(a['last_msg_time']?.toString() ?? '') ??
          DateTime(1970);
      final t2 =
          DateTime.tryParse(b['last_msg_time']?.toString() ?? '') ??
          DateTime(1970);
      return t2.compareTo(t1);
    });

    return {'contact_count': contacts.length, 'contacts': contacts};
  }

  Future<void> removeContactAndClearChat(String u1, String u2) async {
    await _db
        .from('messages')
        .delete()
        .or(
          'and(sender_id.eq.$u1,receiver_id.eq.$u2),and(sender_id.eq.$u2,receiver_id.eq.$u1)',
        );
    await _db
        .from('user_contacts')
        .delete()
        .or(
          'and(user_1_id.eq.$u1,user_2_id.eq.$u2),and(user_1_id.eq.$u2,user_2_id.eq.$u1)',
        );
  }

  Future<List<Map<String, dynamic>>> getGroupMembers(String chatId) async {
    final data = await _db
        .from('user_contacts')
        .select('members,profile_pic,name')
        .eq('chat_id', chatId);
    return List<Map<String, dynamic>>.from(data);
  }

  Future<List<dynamic>> _resolveChatMembers(
    String chatId,
    String fallbackA,
    String fallbackB,
  ) async {
    final cached = AppState.instance.findContactByChatId(chatId);
    if (cached != null && cached['members'] is List) {
      return List<dynamic>.from(cached['members'] as List);
    }
    final row = await _db
        .from('user_contacts')
        .select('members')
        .eq('chat_id', chatId)
        .maybeSingle();
    if (row != null && row['members'] is List) {
      return List<dynamic>.from(row['members'] as List);
    }
    return [fallbackA, fallbackB];
  }

  Future<Map<String, dynamic>?> addMessageFast(
    String sender,
    String receiver,
    String msg,
    String chatId,
    String type, {
    String? localId,
  }) async {
    final members = await _resolveChatMembers(chatId, sender, receiver);
    final Map<String, dynamic> seenData = {
      for (final m in members) m.toString(): sender == m,
    };
    final name = sender != 'Aurex AI'
        ? (FirebaseAuth.instance.currentUser?.displayName ?? 'User')
        : 'Aurex AI';

    final inserted = await _db
        .from('messages')
        .insert({
          'chat_id': chatId,
          'sender_id': sender,
          'receiver_id': receiver,
          'members': members,
          'msg': msg,
          'type': type,
          'msg_seen': jsonEncode(seenData),
          'sender_name': name,
        })
        .select()
        .maybeSingle();

    final lastMsgPreview = MessageParser.formatLastMessagePreview(
      msg,
      type: type,
    );
    await _db
        .from('user_contacts')
        .update({
          'last_msg': lastMsgPreview,
          'last_msg_time': DateTime.now().toUtc().toIso8601String(),
          'msg_seen': seenData,
        })
        .eq('chat_id', chatId);

    if (inserted != null) {
      final mapped = mapMessageRow(inserted);
      AppState.instance.appendMessage(
        chatId,
        mapped,
        replaceLocalId: localId,
      );
      return mapped;
    }
    return null;
  }

  Future<Map<String, dynamic>?> addMsgForChatbot(
    String sender,
    String receiver,
    String msg,
    String type,
    String senderName, {
    String? localId,
  }) async {
    final user = FirebaseAuth.instance.currentUser?.email;
    if (user == null) return null;
    final chatId = MessageParser.buildChatId(sender, receiver);
    await updateLastMsg(chatId, msg);

    final inserted = await _db
        .from('messages')
        .insert({
          'chat_id': chatId,
          'sender_id': sender,
          'receiver_id': receiver,
          'members': [user],
          'sender_name': senderName,
          'type': type,
          'msg': msg,
        })
        .select()
        .maybeSingle();

    if (inserted != null) {
      final mapped = mapMessageRow(inserted);
      AppState.instance.appendMessage(
        chatId,
        mapped,
        replaceLocalId: localId,
      );
      return mapped;
    }
    return null;
  }

  Future<Map<String, dynamic>?> addMessageGrp(
    String sender,
    String chatId,
    String grpName,
    String msg,
    String type,
    bool bot, {
    String? localId,
  }) async {
    final profPic = bot
        ? AppConstants.aiAvatarUrl
        : (FirebaseAuth.instance.currentUser?.photoURL ??
              AppConstants.defaultAvatarUrl);
    final name = bot
        ? 'Aurex AI'
        : (FirebaseAuth.instance.currentUser?.displayName ?? 'User');

    final members = await _resolveChatMembers(chatId, sender, '');
    final Map<String, dynamic> seenData = {
      for (final m in members) m.toString(): sender == m,
    };

    final inserted = await _db
        .from('messages')
        .insert({
          'chat_id': chatId,
          'sender_id': sender,
          'sender_prof_pic': profPic,
          'receiver_id': '',
          'sender_name': name,
          'type': type,
          'members': members,
          'msg_seen': seenData,
          'msg': msg,
        })
        .select()
        .maybeSingle();

    final lastMsgPreview = MessageParser.formatLastMessagePreview(
      msg,
      type: type,
    );
    await _db
        .from('user_contacts')
        .update({
          'last_msg': lastMsgPreview,
          'last_msg_time': DateTime.now().toUtc().toIso8601String(),
          'msg_seen': seenData,
        })
        .eq('chat_id', chatId);

    if (inserted != null) {
      final mapped = mapMessageRow(inserted);
      AppState.instance.appendMessage(
        chatId,
        mapped,
        replaceLocalId: localId,
      );
      return mapped;
    }
    return null;
  }

  Future<List<String>> getUserTokens(String userId) async {
    final tokens = <String>{};
    try {
      final rows = await _db
          .from('user_fcm_tokens')
          .select('fcm_token')
          .eq('user_id', userId);
      for (final row in rows) {
        final t = row['fcm_token']?.toString().trim() ?? '';
        if (t.isNotEmpty) tokens.add(t);
      }
    } catch (_) {}

    try {
      final userRow = await _db
          .from('users')
          .select('fcm_token')
          .eq('user_id', userId)
          .maybeSingle();
      final fallback = userRow?['fcm_token']?.toString().trim() ?? '';
      if (fallback.isNotEmpty) tokens.add(fallback);
    } catch (_) {}

    return tokens.toList();
  }

  Map<String, dynamic> mapMessageRow(
    Map<String, dynamic> m, [
    String? userOverride,
  ]) {
    final currentUser =
        userOverride ?? FirebaseAuth.instance.currentUser?.email ?? '';
    final sender = m['sender_id']?.toString() ?? '';
    return {
      'msg': m['msg']?.toString() ?? '',
      'sender_prof_pic':
          m['sender_prof_pic']?.toString() ?? AppConstants.defaultAvatarUrl,
      'receiver_id': m['receiver_id']?.toString() ?? '',
      'sender_name': m['sender_name']?.toString() ?? '',
      'sender_id': sender,
      'timestamp': m['timestamp'],
      'conversation_id': m['conversation_id'],
      'chat_id': m['chat_id']?.toString() ?? '',
      'user_sent': sender == currentUser ? 'yes' : 'no',
      'type': m['type']?.toString() ?? 'message',
      'msg_seen': m['msg_seen'],
      'members': m['members'],
    };
  }

  /// Fetches only messages newer than [afterTimestamp] (or all if null) and
  /// appends/merges them into [AppState] without overwriting existing messages.
  Future<List<Map<String, dynamic>>> syncNewMessages(
    String chatId, {
    String? afterTimestamp,
  }) async {
    final currentUser = FirebaseAuth.instance.currentUser?.email ?? '';
    var query = _db
        .from('messages')
        .select(
          'msg,timestamp,sender_id,receiver_id,conversation_id,chat_id,sender_name,sender_prof_pic,type,msg_seen,members',
        )
        .eq('chat_id', chatId)
        .contains('members', [currentUser]);

    if (afterTimestamp != null && afterTimestamp.isNotEmpty) {
      query = query.gt('timestamp', afterTimestamp);
    }

    final rows = await query.order('timestamp', ascending: true);
    final messages = rows
        .map<Map<String, dynamic>>((m) => mapMessageRow(m, currentUser))
        .toList();

    for (final m in messages) {
      AppState.instance.appendMessage(chatId, m);
    }
    return messages;
  }

  Future<Map<String, dynamic>> getChat(String chatId) async {
    final currentUser = FirebaseAuth.instance.currentUser?.email ?? '';
    final rows = await _db
        .from('messages')
        .select(
          'msg,timestamp,sender_id,receiver_id,conversation_id,chat_id,sender_name,sender_prof_pic,type,msg_seen,members',
        )
        .eq('chat_id', chatId)
        .contains('members', [currentUser])
        .order('timestamp', ascending: true);

    final messages = rows
        .map<Map<String, dynamic>>((m) => mapMessageRow(m, currentUser))
        .toList();

    return {
      'chat': {
        'chat_id': chatId,
        'message_count': messages.length,
        'messages': messages,
      },
    };
  }

  Future<Map<String, dynamic>> getAllChatsFormatted(String userId) async {
    final rows = await _db
        .from('messages')
        .select(
          'msg,timestamp,sender_id,receiver_id,conversation_id,chat_id,sender_name,sender_prof_pic,type,msg_seen,members',
        )
        .or('members.cs.{$userId}')
        .order('timestamp', ascending: true);

    final Map<String, List<Map<String, dynamic>>> chatMap = {};

    for (final m in rows) {
      final chatId = m['chat_id']?.toString() ?? '';
      if (chatId.isEmpty) continue;
      chatMap.putIfAbsent(chatId, () => []);
      chatMap[chatId]!.add(mapMessageRow(m, userId));
    }

    final Map<String, dynamic> chats = {};
    chatMap.forEach((chatId, messages) {
      chats[chatId] = {
        'chat_id': chatId,
        'message_count': messages.length,
        'messages': messages,
      };
    });

    return {'chats': chats};
  }

  Future<void> addMemberToGroup(String newUserId, String chatId) async {
    final data = await _db
        .from('user_contacts')
        .select('members')
        .eq('chat_id', chatId)
        .maybeSingle();
    if (data == null) return;

    final members = List<String>.from(data['members'] ?? []);
    if (!members.contains(newUserId)) {
      members.add(newUserId);
      await _db
          .from('user_contacts')
          .update({'members': members})
          .eq('chat_id', chatId);
    }
  }

  Future<void> removeMemberFromGroup(String userId, String chatId) async {
    final data = await _db
        .from('user_contacts')
        .select('members')
        .eq('chat_id', chatId)
        .maybeSingle();
    if (data == null) return;

    final members = Set<String>.from(data['members'] ?? []);
    if (members.remove(userId)) {
      await _db
          .from('user_contacts')
          .update({'members': members.toList()})
          .eq('chat_id', chatId);
    }
  }

  Future<void> createGroup(
    List<dynamic> users,
    String name,
    String pic,
    String chatId,
  ) async {
    final email = FirebaseAuth.instance.currentUser?.email;
    final members = List<dynamic>.from(users);
    if (email != null && !members.contains(email)) {
      members.add(email);
    }
    await _db.from('user_contacts').insert({
      'members': members,
      'profile_pic': pic,
      'name': name,
      'group': true,
      'chat_id': chatId,
    });
  }

  Future<void> deleteSingleMessage(String chatId, dynamic convoId) async {
    if (convoId == null) return;
    await _db
        .from('messages')
        .delete()
        .eq('conversation_id', convoId)
        .eq('chat_id', chatId);
    AppState.instance.removeMessage(chatId, convoId);
  }

  Future<void> deleteMessagesBatch(
    String chatId,
    List<dynamic> convoIds,
  ) async {
    final ids = convoIds.where((id) => id != null).toList();
    if (ids.isEmpty) return;
    await _db
        .from('messages')
        .delete()
        .eq('chat_id', chatId)
        .inFilter('conversation_id', ids);
    AppState.instance.removeMessages(chatId, ids);
  }

  Future<void> deleteMsgForUser(String chatId, dynamic convoId) async {
    final user = FirebaseAuth.instance.currentUser?.email;
    if (user == null || convoId == null) return;

    final response = await _db
        .from('messages')
        .select('members')
        .eq('chat_id', chatId)
        .eq('conversation_id', convoId);

    if (response.isEmpty) return;
    final currentMembers = response.first['members'];
    if (currentMembers is! List) return;

    final updatedMembers = currentMembers.where((m) => m != user).toList();
    await _db
        .from('messages')
        .update({'members': updatedMembers})
        .eq('chat_id', chatId)
        .eq('conversation_id', convoId);
    AppState.instance.removeMessage(chatId, convoId);
  }

  Future<void> deleteMsgsForUserBatch(
    String chatId,
    List<dynamic> convoIds,
  ) async {
    final user = FirebaseAuth.instance.currentUser?.email;
    final ids = convoIds.where((id) => id != null).toList();
    if (user == null || ids.isEmpty) return;

    final rows = await _db
        .from('messages')
        .select('conversation_id,members')
        .eq('chat_id', chatId)
        .inFilter('conversation_id', ids);

    final futures = <Future<dynamic>>[];
    for (final row in rows) {
      final cid = row['conversation_id'];
      final currentMembers = row['members'];
      if (cid == null || currentMembers is! List) continue;
      final updatedMembers = currentMembers.where((m) => m != user).toList();
      futures.add(
        _db
            .from('messages')
            .update({'members': updatedMembers})
            .eq('chat_id', chatId)
            .eq('conversation_id', cid),
      );
    }
    if (futures.isNotEmpty) {
      await Future.wait(futures);
    }
    AppState.instance.removeMessages(chatId, ids);
  }

  Future<void> clearChat(String chatId) async {
    await _db
        .from('messages')
        .delete()
        .eq('chat_id', chatId)
        .gt('conversation_id', 0);
    await _db
        .from('user_contacts')
        .update({'last_msg': ''})
        .eq('chat_id', chatId);
    AppState.instance.clearChatLocally(chatId);
  }

  Future<List<dynamic>> searchUsers(String query) async {
    return _db
        .from('users')
        .select('user_id,name,profile_pic')
        .or('user_id.ilike.%$query%,name.ilike.%$query%');
  }

  Future<String?> getUserToken(String userId) async {
    final r = await _db
        .from('users')
        .select('fcm_token')
        .eq('user_id', userId)
        .maybeSingle();
    return r?['fcm_token']?.toString();
  }

  Future<void> updateUserProfilePic(String email, String url) async {
    await _db
        .from('users')
        .update({'user_id': email, 'profile_pic': url})
        .eq('user_id', email);
  }

  Future<void> updateUserDisplayName(String email, String name) async {
    await _db
        .from('users')
        .update({'user_id': email, 'name': name})
        .eq('user_id', email);
  }

  Future<void> updateUserBio(String email, String bio) async {
    await _db
        .from('users')
        .update({'bio': bio})
        .eq('user_id', email);
  }

  Future<void> updateGroupProfilePic(String chatId, String url) async {
    await _db
        .from('user_contacts')
        .update({'profile_pic': url})
        .eq('chat_id', chatId);
  }

  Future<void> updateGroupName(String chatId, String name) async {
    await _db
        .from('user_contacts')
        .update({'name': name})
        .eq('chat_id', chatId);
  }

  Future<List<Map<String, dynamic>>> getUsersByIds(List<dynamic> ids) async {
    if (ids.isEmpty) return [];
    final rows = await _db
        .from('users')
        .select('name,profile_pic,user_id')
        .inFilter('user_id', ids);
    return List<Map<String, dynamic>>.from(rows);
  }

  int _uploadSeq = 0;

  Future<String> uploadImageBytes(
    Uint8List bytes, {
    String extension = 'jpg',
  }) async {
    final ext = extension.toLowerCase().replaceAll('.', '');
    final safeExt =
        (ext == 'png' || ext == 'webp' || ext == 'gif') ? ext : 'jpg';
    final contentType = safeExt == 'png'
        ? 'image/png'
        : safeExt == 'webp'
            ? 'image/webp'
            : safeExt == 'gif'
                ? 'image/gif'
                : 'image/jpeg';
    final name =
        '${DateTime.now().microsecondsSinceEpoch}_${_uploadSeq++}.$safeExt';
    await _db.storage.from('images').uploadBinary(
          'uploads/$name',
          bytes,
          fileOptions: FileOptions(contentType: contentType),
        );
    return _db.storage.from('images').getPublicUrl('uploads/$name');
  }

  /// Uploads a compressed voice note (m4a/webm/ogg/wav) to Supabase Storage.
  /// Reuses the existing `images` bucket under `voice/` so no extra bucket
  /// setup is required.
  Future<String> uploadAudioBytes(
    Uint8List bytes, {
    String extension = 'm4a',
  }) async {
    final ext = extension.toLowerCase().replaceAll('.', '');
    final safeExt = (ext == 'webm' ||
            ext == 'ogg' ||
            ext == 'wav' ||
            ext == 'mp3' ||
            ext == 'aac')
        ? ext
        : 'm4a';
    final contentType = safeExt == 'webm'
        ? 'audio/webm'
        : safeExt == 'ogg'
            ? 'audio/ogg'
            : safeExt == 'wav'
                ? 'audio/wav'
                : safeExt == 'mp3'
                    ? 'audio/mpeg'
                    : safeExt == 'aac'
                        ? 'audio/aac'
                        : 'audio/mp4';
    final name =
        '${DateTime.now().microsecondsSinceEpoch}_${_uploadSeq++}.$safeExt';
    await _db.storage.from('images').uploadBinary(
          'voice/$name',
          bytes,
          fileOptions: FileOptions(contentType: contentType),
        );
    return _db.storage.from('images').getPublicUrl('voice/$name');
  }
}
