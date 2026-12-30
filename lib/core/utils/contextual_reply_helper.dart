import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/sound_service.dart';
import 'package:aera/core/services/sync_queue_service.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:flutter/services.dart';

/// Sends a contextual quoted reply directly into a 1-to-1 chat
/// for Notes, Stories (Loom), or Wisps.
Future<void> sendContextualChatReply({
  required String peerId,
  required String peerName,
  required String quotedLabel,
  required String replyText,
  String? quotedImageUrl,
  String? kind,
}) async {
  final myEmail = AuthService.instance.currentEmail ?? '';
  final cleanReply = replyText.trim();
  if (myEmail.isEmpty || peerId.isEmpty || peerId == myEmail || cleanReply.isEmpty) {
    return;
  }

  final chatId = MessageParser.buildChatId(myEmail, peerId);
  final originalMsg = (quotedImageUrl != null && quotedImageUrl.isNotEmpty)
      ? MessageParser.encodeImageMessage(quotedImageUrl, quotedLabel)
      : quotedLabel;

  final encoded = MessageParser.encodeReplyMessage(
    senderName: peerName.isNotEmpty ? peerName : peerId.split('@').first,
    originalMsg: originalMsg,
    replyText: cleanReply,
    kind: kind,
  );

  HapticFeedback.lightImpact();
  SoundService.instance.playSendPop();

  await SyncQueueService.instance.enqueueDirectMessage(
    chatId: chatId,
    senderEmail: myEmail,
    receiverId: peerId,
    msg: encoded,
    type: 'reply',
  );
}
