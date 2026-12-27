import 'dart:async';

import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/ai_service.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/media_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:flutter/foundation.dart';
import 'package:hive_flutter/hive_flutter.dart';
import 'package:image_picker/image_picker.dart';

class SyncQueueService {
  SyncQueueService._();
  static final SyncQueueService instance = SyncQueueService._();

  bool _isFlushing = false;
  Timer? _retryTimer;
  VoidCallback? _boxListener;

  final ValueNotifier<bool> isSyncingNotifier = ValueNotifier<bool>(false);
  final ValueNotifier<int> pendingCountNotifier = ValueNotifier<int>(0);

  Box get _box => Hive.box(AppConstants.hiveBoxOutbox);

  void _syncPendingCount() {
    pendingCountNotifier.value = _box.length;
  }

  void startAutoRetry() {
    _syncPendingCount();
    if (_boxListener == null) {
      _boxListener = _syncPendingCount;
      _box.listenable().addListener(_boxListener!);
    }
    _retryTimer?.cancel();
    _retryTimer = Timer.periodic(const Duration(seconds: 12), (_) {
      _syncPendingCount();
      if (_box.isNotEmpty) {
        flushQueue();
      }
    });
  }

  void stopAutoRetry() {
    _retryTimer?.cancel();
    _retryTimer = null;
    if (_boxListener != null) {
      _box.listenable().removeListener(_boxListener!);
      _boxListener = null;
    }
  }

  int get pendingCount => _box.length;

  Future<void> enqueueDirectMessage({
    required String chatId,
    required String senderEmail,
    required String receiverId,
    required String msg,
    required String type,
    String? aiPrompt,
    bool useContextSearch = false,
    List<String> imageUrls = const [],
  }) async {
    final localId = 'local_${DateTime.now().microsecondsSinceEpoch}';
    AppState.instance.appendMessage(chatId, {
      'local_id': localId,
      'user_sent': 'yes',
      'type': 'temp',
      'msg': msg,
      'timestamp': DateTime.now().toUtc().toIso8601String(),
    });

    await _box.put(localId, {
      'kind': 'direct_text',
      'local_id': localId,
      'chat_id': chatId,
      'sender': senderEmail,
      'receiver': receiverId,
      'msg': msg,
      'msg_type': type,
      'ai_prompt': aiPrompt,
      'use_context': useContextSearch,
      if (imageUrls.isNotEmpty) 'ai_image_urls': imageUrls,
    });

    unawaited(flushQueue());
  }

  Future<void> enqueueDirectImage({
    required String chatId,
    required String senderEmail,
    required String receiverId,
    required String imagePath,
    required String caption,
    List<String> aiImagePaths = const [],
  }) async {
    final localId = 'local_${DateTime.now().microsecondsSinceEpoch}';
    final previewMsg = caption.isNotEmpty ? '📷 $caption' : '📷 Image (queued)';
    AppState.instance.appendMessage(chatId, {
      'local_id': localId,
      'user_sent': 'yes',
      'type': 'temp',
      'msg': previewMsg,
      'local_image_path': imagePath,
      'caption': caption,
      'timestamp': DateTime.now().toUtc().toIso8601String(),
    });

    await _box.put(localId, {
      'kind': 'direct_image',
      'local_id': localId,
      'chat_id': chatId,
      'sender': senderEmail,
      'receiver': receiverId,
      'image_path': imagePath,
      'caption': caption,
      if (aiImagePaths.isNotEmpty) 'ai_image_paths': aiImagePaths,
    });

    unawaited(flushQueue());
  }

  Future<void> enqueueGroupMessage({
    required String chatId,
    required String senderEmail,
    required String groupName,
    required String msg,
    required String type,
    String? aiPrompt,
    List<String> imageUrls = const [],
  }) async {
    final localId = 'local_${DateTime.now().microsecondsSinceEpoch}';
    AppState.instance.appendMessage(chatId, {
      'local_id': localId,
      'user_sent': 'yes',
      'type': 'temp',
      'msg': msg,
      'timestamp': DateTime.now().toUtc().toIso8601String(),
    });

    await _box.put(localId, {
      'kind': 'group_text',
      'local_id': localId,
      'chat_id': chatId,
      'sender': senderEmail,
      'group_name': groupName,
      'msg': msg,
      'msg_type': type,
      'ai_prompt': aiPrompt,
      if (imageUrls.isNotEmpty) 'ai_image_urls': imageUrls,
    });

    unawaited(flushQueue());
  }

  Future<void> enqueueGroupImage({
    required String chatId,
    required String senderEmail,
    required String groupName,
    required String imagePath,
    required String caption,
    List<String> aiImagePaths = const [],
  }) async {
    final localId = 'local_${DateTime.now().microsecondsSinceEpoch}';
    final previewMsg = caption.isNotEmpty ? '📷 $caption' : '📷 Image (queued)';
    AppState.instance.appendMessage(chatId, {
      'local_id': localId,
      'user_sent': 'yes',
      'type': 'temp',
      'msg': previewMsg,
      'local_image_path': imagePath,
      'caption': caption,
      'timestamp': DateTime.now().toUtc().toIso8601String(),
    });

    await _box.put(localId, {
      'kind': 'group_image',
      'local_id': localId,
      'chat_id': chatId,
      'sender': senderEmail,
      'group_name': groupName,
      'image_path': imagePath,
      'caption': caption,
      if (aiImagePaths.isNotEmpty) 'ai_image_paths': aiImagePaths,
    });

    unawaited(flushQueue());
  }

  Future<void> enqueueChatbotMessage({
    required String chatId,
    required String senderEmail,
    required String senderName,
    required String msg,
    required String type,
    required String aiPrompt,
    List<String> imageUrls = const [],
  }) async {
    final localId = 'local_${DateTime.now().microsecondsSinceEpoch}';
    AppState.instance.appendMessage(chatId, {
      'local_id': localId,
      'user_sent': 'yes',
      'type': 'temp',
      'msg': msg,
      'timestamp': DateTime.now().toUtc().toIso8601String(),
    });

    await _box.put(localId, {
      'kind': 'chatbot_text',
      'local_id': localId,
      'chat_id': chatId,
      'sender': senderEmail,
      'sender_name': senderName,
      'msg': msg,
      'msg_type': type,
      'ai_prompt': aiPrompt,
      if (imageUrls.isNotEmpty) 'ai_image_urls': imageUrls,
    });

    unawaited(flushQueue());
  }

  Future<void> enqueueChatbotImages({
    required String chatId,
    required String senderEmail,
    required String senderName,
    required List<String> imagePaths,
    required String caption,
  }) async {
    if (imagePaths.isEmpty) return;
    final baseTs = DateTime.now().microsecondsSinceEpoch;
    final localIds = <String>[];
    for (var i = 0; i < imagePaths.length; i++) {
      final localId = 'local_${baseTs}_$i';
      localIds.add(localId);
      final itemCaption = i == imagePaths.length - 1 ? caption : '';
      final previewMsg =
          itemCaption.isNotEmpty ? '📷 $itemCaption' : '📷 Image (queued)';
      AppState.instance.appendMessage(chatId, {
        'local_id': localId,
        'user_sent': 'yes',
        'type': 'temp',
        'msg': previewMsg,
        'local_image_path': imagePaths[i],
        'caption': itemCaption,
        'timestamp': DateTime.now().toUtc().toIso8601String(),
      });
    }

    final queueId = localIds.first;
    await _box.put(queueId, {
      'kind': 'chatbot_images',
      'local_id': queueId,
      'local_ids': localIds,
      'chat_id': chatId,
      'sender': senderEmail,
      'sender_name': senderName,
      'image_paths': imagePaths,
      'caption': caption,
    });

    unawaited(flushQueue());
  }

  Future<void> enqueueDeleteMessage({
    required String chatId,
    required dynamic convoId,
  }) async {
    if (convoId == null) return;
    AppState.instance.markPendingDeletes(chatId, [convoId]);
    final key = 'del_${DateTime.now().microsecondsSinceEpoch}';
    await _box.put(key, {
      'kind': 'delete_msg',
      'chat_id': chatId,
      'convo_id': convoId,
    });
    unawaited(flushQueue());
  }

  Future<void> enqueueBatchDeleteMessages({
    required String chatId,
    required List<dynamic> convoIds,
  }) async {
    final ids = convoIds.where((id) => id != null).toList();
    if (ids.isEmpty) return;
    AppState.instance.markPendingDeletes(chatId, ids);
    final key = 'delb_${DateTime.now().microsecondsSinceEpoch}';
    await _box.put(key, {
      'kind': 'delete_msgs_batch',
      'chat_id': chatId,
      'convo_ids': ids,
    });
    unawaited(flushQueue());
  }

  Future<void> enqueueDeleteMessageForMe({
    required String chatId,
    required dynamic convoId,
  }) async {
    if (convoId == null) return;
    AppState.instance.markPendingDeletes(chatId, [convoId]);
    final key = 'delfm_${DateTime.now().microsecondsSinceEpoch}';
    await _box.put(key, {
      'kind': 'delete_msg_for_me',
      'chat_id': chatId,
      'convo_id': convoId,
    });
    unawaited(flushQueue());
  }

  Future<void> enqueueBatchDeleteMessagesForMe({
    required String chatId,
    required List<dynamic> convoIds,
  }) async {
    final ids = convoIds.where((id) => id != null).toList();
    if (ids.isEmpty) return;
    AppState.instance.markPendingDeletes(chatId, ids);
    final key = 'delfmb_${DateTime.now().microsecondsSinceEpoch}';
    await _box.put(key, {
      'kind': 'delete_msgs_for_me_batch',
      'chat_id': chatId,
      'convo_ids': ids,
    });
    unawaited(flushQueue());
  }

  Future<void> enqueueClearChat({required String chatId}) async {
    AppState.instance.clearChatLocally(chatId);
    final key = 'clr_${DateTime.now().microsecondsSinceEpoch}';
    await _box.put(key, {
      'kind': 'clear_chat',
      'chat_id': chatId,
    });
    unawaited(flushQueue());
  }

  Future<void> enqueueRemoveContact({
    required String myEmail,
    required String contactId,
    required String chatId,
  }) async {
    AppState.instance.removeContactLocally(chatId);
    final key = 'rmc_${DateTime.now().microsecondsSinceEpoch}';
    await _box.put(key, {
      'kind': 'remove_contact',
      'my_email': myEmail,
      'contact_id': contactId,
    });
    unawaited(flushQueue());
  }

  Future<void> enqueueLeaveGroup({
    required String myEmail,
    required String chatId,
  }) async {
    AppState.instance.removeContactLocally(chatId);
    final key = 'lvg_${DateTime.now().microsecondsSinceEpoch}';
    await _box.put(key, {
      'kind': 'leave_group',
      'my_email': myEmail,
      'chat_id': chatId,
    });
    unawaited(flushQueue());
  }

  Future<void> enqueueUpdateProfile({
    required String email,
    required String name,
    String? bio,
  }) async {
    final key = 'prof_${DateTime.now().microsecondsSinceEpoch}';
    await _box.put(key, {
      'kind': 'update_profile',
      'email': email,
      'name': name,
      'bio': bio,
    });
    unawaited(flushQueue());
  }

  Future<void> enqueueUpdateGroupName({
    required String chatId,
    required String name,
  }) async {
    final key = 'gname_${DateTime.now().microsecondsSinceEpoch}';
    await _box.put(key, {
      'kind': 'update_group_name',
      'chat_id': chatId,
      'name': name,
    });
    unawaited(flushQueue());
  }

  Future<void> flushQueue() async {
    _syncPendingCount();
    if (_isFlushing || _box.isEmpty || !AuthService.instance.isLoggedIn) {
      return;
    }
    _isFlushing = true;
    isSyncingNotifier.value = true;

    try {
      final keys = _box.keys.toList();
      for (final key in keys) {
        final raw = _box.get(key);
        if (raw is! Map) {
          await _box.delete(key);
          _syncPendingCount();
          continue;
        }
        final item = Map<String, dynamic>.from(raw);
        final success = await _processItem(item);
        if (success) {
          await _box.delete(key);
          _syncPendingCount();
        } else {
          // Stop flushing further items on network failure to preserve order
          break;
        }
      }
    } finally {
      _isFlushing = false;
      isSyncingNotifier.value = false;
      _syncPendingCount();
    }
  }

  Future<bool> _processItem(Map<String, dynamic> item) async {
    final kind = item['kind']?.toString() ?? '';
    final chatId = item['chat_id']?.toString() ?? '';
    final localId = item['local_id']?.toString() ?? '';

    try {
      switch (kind) {
        case 'direct_text':
          final inserted = await chatApi.addMessageFast(
            item['sender'].toString(),
            item['receiver'].toString(),
            item['msg'].toString(),
            chatId,
            item['msg_type'].toString(),
            localId: localId,
          );
          if (inserted == null) return false;
          _refreshContactsQuietly();
          final aiPrompt = item['ai_prompt']?.toString();
          if (aiPrompt != null && aiPrompt.isNotEmpty) {
            final aiImageUrls = (item['ai_image_urls'] as List?)
                    ?.map((e) => e.toString())
                    .toList() ??
                const [];
            final isReply = item['msg_type']?.toString() == 'reply';
            final parsedReply = isReply
                ? MessageParser.parseReplyMessage(item['msg'].toString())
                : null;
            unawaited(_sendDirectAiReply(
              chatId: chatId,
              receiverId: item['receiver'].toString(),
              prompt: parsedReply != null ? parsedReply.replyBody : aiPrompt,
              useContext: item['use_context'] == true,
              repliedMessage: parsedReply != null
                  ? MessageParser.extractDisplayPreview(parsedReply.quotedBody)
                  : '',
              repliedSender: parsedReply?.senderName ?? '',
              imageUrls: aiImageUrls,
            ));
          }
          return true;

        case 'direct_image':
          final file = XFile(item['image_path'].toString());
          final url = await MediaService.instance.uploadImageFile(file);
          final caption = item['caption']?.toString() ?? '';
          final encoded = MessageParser.encodeImageMessage(
            url,
            caption,
          );
          AppState.instance.updateTempMessageMsg(chatId, localId, encoded);
          final inserted = await chatApi.addMessageFast(
            item['sender'].toString(),
            item['receiver'].toString(),
            encoded,
            chatId,
            'image',
            localId: localId,
          );
          if (inserted == null) return false;
          _refreshContactsQuietly();
          if (caption.contains('@Aurex')) {
            final extraPaths = (item['ai_image_paths'] as List?)
                    ?.map((e) => e.toString())
                    .toList() ??
                const [];
            unawaited(_sendDirectAiReply(
              chatId: chatId,
              receiverId: item['receiver'].toString(),
              prompt: caption,
              useContext: false,
              imagePaths: extraPaths.isNotEmpty ? extraPaths : [file.path],
            ));
          }
          return true;

        case 'group_text':
          final inserted = await chatApi.addMessageGrp(
            item['sender'].toString(),
            chatId,
            item['group_name'].toString(),
            item['msg'].toString(),
            item['msg_type'].toString(),
            false,
            localId: localId,
          );
          if (inserted == null) return false;
          _refreshContactsQuietly();
          final aiPrompt = item['ai_prompt']?.toString();
          if (aiPrompt != null && aiPrompt.isNotEmpty) {
            final aiImageUrls = (item['ai_image_urls'] as List?)
                    ?.map((e) => e.toString())
                    .toList() ??
                const [];
            final isReply = item['msg_type']?.toString() == 'reply';
            final parsedReply = isReply
                ? MessageParser.parseReplyMessage(item['msg'].toString())
                : null;
            unawaited(_sendGroupAiReply(
              chatId: chatId,
              groupName: item['group_name'].toString(),
              prompt: parsedReply != null ? parsedReply.replyBody : aiPrompt,
              repliedMessage: parsedReply != null
                  ? MessageParser.extractDisplayPreview(parsedReply.quotedBody)
                  : '',
              repliedSender: parsedReply?.senderName ?? '',
              imageUrls: aiImageUrls,
            ));
          }
          return true;

        case 'group_image':
          final file = XFile(item['image_path'].toString());
          final url = await MediaService.instance.uploadImageFile(file);
          final caption = item['caption']?.toString() ?? '';
          final encoded = MessageParser.encodeImageMessage(
            url,
            caption,
          );
          AppState.instance.updateTempMessageMsg(chatId, localId, encoded);
          final inserted = await chatApi.addMessageGrp(
            item['sender'].toString(),
            chatId,
            item['group_name'].toString(),
            encoded,
            'image',
            false,
            localId: localId,
          );
          if (inserted == null) return false;
          _refreshContactsQuietly();
          if (caption.contains('@Aurex')) {
            final extraPaths = (item['ai_image_paths'] as List?)
                    ?.map((e) => e.toString())
                    .toList() ??
                const [];
            unawaited(_sendGroupAiReply(
              chatId: chatId,
              groupName: item['group_name'].toString(),
              prompt: caption,
              imagePaths: extraPaths.isNotEmpty ? extraPaths : [file.path],
            ));
          }
          return true;

        case 'chatbot_text':
          final inserted = await chatApi.addMsgForChatbot(
            item['sender'].toString(),
            'chatbot',
            item['msg'].toString(),
            item['msg_type'].toString(),
            item['sender_name'].toString(),
            localId: localId,
          );
          if (inserted == null) return false;
          final chatbotImgUrls = (item['ai_image_urls'] as List?)
                  ?.map((e) => e.toString())
                  .toList() ??
              const [];
          final isReply = item['msg_type']?.toString() == 'reply';
          final parsedReply = isReply
              ? MessageParser.parseReplyMessage(item['msg'].toString())
              : null;
          final contextSummary = _buildChatbotContextSummary(
            chatId,
            item['sender'].toString(),
            excludeLastMsg: true,
          );
          await AiService.instance.requestServerReply(
            prompt: parsedReply != null
                ? parsedReply.replyBody
                : item['ai_prompt'].toString(),
            chatId: chatId,
            senderId: item['sender'].toString(),
            receiverId: item['sender'].toString(),
            isChatbot: true,
            useContextSearch: false,
            contextSnippet: contextSummary,
            repliedMessage: parsedReply != null
                ? MessageParser.extractDisplayPreview(parsedReply.quotedBody)
                : '',
            repliedSender: parsedReply?.senderName ?? '',
            imageUrls: chatbotImgUrls,
          );
          return true;

        case 'chatbot_images':
          final rawPaths = (item['image_paths'] as List?) ?? const [];
          final rawLocalIds = (item['local_ids'] as List?) ?? const [];
          final caption = item['caption']?.toString() ?? '';
          final existingPaths = <String>[];
          for (var i = 0; i < rawPaths.length; i++) {
            final path = rawPaths[i].toString();
            final file = XFile(path);
            existingPaths.add(path);
            final lid = i < rawLocalIds.length ? rawLocalIds[i].toString() : '';
            final url = await MediaService.instance.uploadImageFile(file);
            final itemCaption = i == rawPaths.length - 1 ? caption : '';
            final encoded = MessageParser.encodeImageMessage(url, itemCaption);
            if (lid.isNotEmpty) {
              AppState.instance.updateTempMessageMsg(chatId, lid, encoded);
            }
            final inserted = await chatApi.addMsgForChatbot(
              item['sender'].toString(),
              'chatbot',
              encoded,
              'image',
              item['sender_name'].toString(),
              localId: lid.isNotEmpty ? lid : null,
            );
            if (inserted == null) return false;
          }
          if (existingPaths.isEmpty) return true;
          final imgContextSummary = _buildChatbotContextSummary(
            chatId,
            item['sender'].toString(),
            excludeLastMsg: true,
          );
          await AiService.instance.requestServerReply(
            prompt: caption,
            chatId: chatId,
            senderId: item['sender'].toString(),
            receiverId: item['sender'].toString(),
            isChatbot: true,
            useContextSearch: false,
            contextSnippet: imgContextSummary,
            imagePaths: existingPaths,
          );
          return true;

        case 'delete_msg':
          await chatApi.deleteSingleMessage(
            chatId,
            item['convo_id'],
          );
          AppState.instance.clearPendingDeletes(chatId, [item['convo_id']]);
          return true;

        case 'delete_msgs_batch':
          final batchIds = (item['convo_ids'] as List?) ?? const [];
          await chatApi.deleteMessagesBatch(chatId, batchIds);
          AppState.instance.clearPendingDeletes(chatId, batchIds);
          return true;

        case 'delete_msg_for_me':
          await chatApi.deleteMsgForUser(
            chatId,
            item['convo_id'],
          );
          AppState.instance.clearPendingDeletes(chatId, [item['convo_id']]);
          return true;

        case 'delete_msgs_for_me_batch':
          final batchIds = (item['convo_ids'] as List?) ?? const [];
          await chatApi.deleteMsgsForUserBatch(chatId, batchIds);
          AppState.instance.clearPendingDeletes(chatId, batchIds);
          return true;

        case 'clear_chat':
          await chatApi.clearChat(chatId);
          return true;

        case 'remove_contact':
          await chatApi.removeContactAndClearChat(
            item['my_email'].toString(),
            item['contact_id'].toString(),
          );
          return true;

        case 'leave_group':
          await chatApi.removeMemberFromGroup(
            item['my_email'].toString(),
            chatId,
          );
          return true;

        case 'update_profile':
          final email = item['email'].toString();
          final name = item['name'].toString();
          final bio = item['bio']?.toString();
          await AuthService.instance.currentUser?.updateDisplayName(name);
          await chatApi.updateUserDisplayName(email, name);
          if (bio != null) {
            await chatApi.updateUserBio(email, bio);
          }
          return true;

        case 'update_group_name':
          await chatApi.updateGroupName(chatId, item['name'].toString());
          return true;

        default:
          return true;
      }
    } catch (_) {
      return false;
    }
  }

  Future<void> _sendDirectAiReply({
    required String chatId,
    required String receiverId,
    required String prompt,
    required bool useContext,
    String repliedMessage = '',
    String repliedSender = '',
    List<String> imagePaths = const [],
    List<String> imageUrls = const [],
  }) async {
    unawaited(chatApi.setTypingStatus(chatId, true, userId: 'Aurex'));
    try {
      final members = chatId.contains('__')
          ? chatId.split('__')
          : <String>[receiverId];
      await AiService.instance.requestServerReply(
        prompt: prompt,
        chatId: chatId,
        senderId: AuthService.instance.currentEmail ?? '',
        receiverId: receiverId,
        isGroup: false,
        useContextSearch: useContext,
        repliedMessage: repliedMessage,
        repliedSender: repliedSender,
        members: members,
        imagePaths: imagePaths,
        imageUrls: imageUrls,
      );
    } catch (_) {
    } finally {
      unawaited(chatApi.setTypingStatus(chatId, false, userId: 'Aurex'));
    }
  }

  Future<void> _sendGroupAiReply({
    required String chatId,
    required String groupName,
    required String prompt,
    String repliedMessage = '',
    String repliedSender = '',
    List<String> imagePaths = const [],
    List<String> imageUrls = const [],
  }) async {
    unawaited(chatApi.setTypingStatus(chatId, true, userId: 'Aurex'));
    try {
      final contact = AppState.instance.findContactByChatId(chatId);
      final rawMembers = contact?['members'] as List? ?? const [];
      final members = rawMembers.map((e) => e.toString()).toList();
      await AiService.instance.requestServerReply(
        prompt: prompt,
        chatId: chatId,
        senderId: AuthService.instance.currentEmail ?? '',
        isGroup: true,
        repliedMessage: repliedMessage,
        repliedSender: repliedSender,
        members: members,
        imagePaths: imagePaths,
        imageUrls: imageUrls,
      );
    } catch (_) {
    } finally {
      unawaited(chatApi.setTypingStatus(chatId, false, userId: 'Aurex'));
    }
  }

  String _buildChatbotContextSummary(
    String chatId,
    String userEmail, {
    bool excludeLastMsg = false,
  }) {
    final all = AppState.instance.getChatMessages(chatId);
    final filtered = all.where((m) {
      final type = m['type']?.toString() ?? '';
      return type != 'temp' && (m['msg']?.toString().trim().isNotEmpty ?? false);
    }).toList();
    if (filtered.isEmpty) return '';

    if (!AppState.instance.aiContextEnabled.value) return '';
    final depth = AppState.instance.aiContextDepth.value.clamp(2, 20);
    final end = excludeLastMsg && filtered.length > 1
        ? filtered.length - 1
        : filtered.length;
    final start = end > depth ? end - depth : 0;
    final recent = filtered.sublist(start, end);

    final lines = <String>[];
    var totalChars = 0;
    for (final m in recent) {
      final senderId = m['sender_id']?.toString() ?? '';
      final speaker = (senderId == 'chatbot' || senderId == 'Aurex AI')
          ? 'Aurex'
          : (senderId == userEmail ? 'User' : 'User');
      final raw = m['msg']?.toString() ?? '';
      final type = m['type']?.toString() ?? 'message';
      var text = MessageParser.extractDisplayPreview(raw, type: type)
          .replaceAll(RegExp(r'\s+'), ' ')
          .trim();
      if (text.isEmpty) continue;
      if (text.length > 140) {
        text = '${text.substring(0, 140)}...';
      }
      final line = '$speaker: $text';
      if (totalChars + line.length > 900) break;
      lines.add(line);
      totalChars += line.length;
    }
    return lines.join('\n');
  }

  Future<void> _refreshContactsQuietly() async {
    final email = AuthService.instance.currentEmail;
    if (email == null) return;
    try {
      final data = await chatApi.getUserContacts(email);
      AppState.instance.updateContacts(data);
    } catch (_) {}
  }
}
