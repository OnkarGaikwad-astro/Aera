import 'dart:convert';

import 'package:aera/core/constants/app_constants.dart';

class ParsedImageMessage {
  final String imageUrl;
  final String caption;

  const ParsedImageMessage({required this.imageUrl, required this.caption});
}

class ParsedReplyMessage {
  final String senderName;
  final String quotedBody;
  final String replyBody;

  const ParsedReplyMessage({
    required this.senderName,
    required this.quotedBody,
    required this.replyBody,
  });
}

class MessageParser {
  MessageParser._();

  static String buildChatId(String a, String b) {
    final pair = [a, b]..sort();
    return pair.join('__');
  }

  static bool isImageMessage(String msg) {
    return msg.contains(AppConstants.secretMarker);
  }

  /// Parses `<secretMarker><url>cpn<caption>` safely.
  static ParsedImageMessage? parseImageMessage(String raw) {
    if (!raw.contains(AppConstants.secretMarker)) return null;
    final afterMarker = raw.split(AppConstants.secretMarker).last;
    final cpnIndex = afterMarker.indexOf(AppConstants.captionDelimiter);
    if (cpnIndex == -1) {
      return ParsedImageMessage(imageUrl: afterMarker.trim(), caption: '');
    }
    final url = afterMarker.substring(0, cpnIndex).trim();
    final caption = afterMarker
        .substring(cpnIndex + AppConstants.captionDelimiter.length)
        .trim();
    return ParsedImageMessage(imageUrl: url, caption: caption);
  }

  static String encodeImageMessage(String url, String caption) {
    return '${AppConstants.secretMarker}$url${AppConstants.captionDelimiter}$caption';
  }

  /// Parses `<senderName> rpy <quotedMsg> rpy <replyText>` safely even if
  /// the body itself contains `"rpy"`.
  static ParsedReplyMessage parseReplyMessage(String raw) {
    final parts = raw.split('rpy');
    if (parts.length < 3) {
      return ParsedReplyMessage(
        senderName: '',
        quotedBody: '',
        replyBody: raw.trim(),
      );
    }
    final sender = parts.first.trim();
    final quoted = parts[1].trim();
    final body = parts.sublist(2).join('rpy').trim();
    return ParsedReplyMessage(
      senderName: sender,
      quotedBody: quoted,
      replyBody: body,
    );
  }

  static String encodeReplyMessage({
    required String senderName,
    required String originalMsg,
    required String replyText,
  }) {
    final quotedPreview = extractDisplayPreview(originalMsg);
    return '$senderName rpy $quotedPreview rpy $replyText';
  }

  static String extractDisplayPreview(String raw) {
    if (raw.contains('rpy')) {
      return parseReplyMessage(raw).replyBody;
    }
    if (isImageMessage(raw)) {
      final img = parseImageMessage(raw);
      if (img != null && img.caption.isNotEmpty) {
        return img.caption;
      }
      return '◯ Image';
    }
    return raw.trim();
  }

  static String formatLastMessagePreview(String raw) {
    if (raw.isEmpty) return 'Send first message';
    if (isImageMessage(raw) && !raw.contains('rpy')) {
      return ' ◯ Image';
    }
    if (raw.contains('rpy')) {
      final reply = parseReplyMessage(raw);
      if (isImageMessage(reply.replyBody)) return ' ◯ Image';
      return reply.replyBody.isEmpty ? 'Send first message' : reply.replyBody;
    }
    return raw;
  }

  static Map<String, dynamic> decodeSeenMap(dynamic raw) {
    if (raw == null) return {};
    if (raw is Map) {
      return Map<String, dynamic>.from(raw);
    }
    if (raw is String && raw.isNotEmpty) {
      try {
        final decoded = jsonDecode(raw);
        if (decoded is Map) {
          return Map<String, dynamic>.from(decoded);
        }
      } catch (_) {}
    }
    return {};
  }

  static String formatTime(dynamic timestamp) {
    if (timestamp == null) return '';
    final dt = DateTime.tryParse(timestamp.toString())?.toLocal();
    if (dt == null) return '';
    final hh = dt.hour.toString().padLeft(2, '0');
    final mm = dt.minute.toString().padLeft(2, '0');
    return '$hh:$mm';
  }

  static String formatDate(dynamic timestamp) {
    if (timestamp == null) return '';
    final dt = DateTime.tryParse(timestamp.toString())?.toLocal();
    if (dt == null) return '';
    final y = dt.year.toString().padLeft(4, '0');
    final m = dt.month.toString().padLeft(2, '0');
    final d = dt.day.toString().padLeft(2, '0');
    return '$y-$m-$d';
  }

  static String highQualityAvatarUrl(String url) {
    if (url.isEmpty) return AppConstants.defaultAvatarUrl;
    return url.replaceAll(RegExp(r's\d+-c'), 's800-c');
  }
}
