import 'dart:convert';

import 'package:aera/core/constants/app_constants.dart';

class ParsedImageMessage {
  final String imageUrl;
  final String caption;
  final bool isSavedWisp;

  const ParsedImageMessage({
    required this.imageUrl,
    required this.caption,
    this.isSavedWisp = false,
  });
}

class ParsedVoiceMessage {
  final String audioUrl;
  final int durationSeconds;
  final List<int> waveform;

  const ParsedVoiceMessage({
    required this.audioUrl,
    required this.durationSeconds,
    this.waveform = const [],
  });
}

class ParsedReplyMessage {
  final String senderName;
  final String quotedBody;
  final String replyBody;
  final String? replyToId;
  final String? kind; // 'note' | 'story' | 'wisp' | null

  const ParsedReplyMessage({
    required this.senderName,
    required this.quotedBody,
    required this.replyBody,
    this.replyToId,
    this.kind,
  });
}

class MessageParser {
  MessageParser._();

  static String buildChatId(String a, String b) {
    final pair = [a, b]..sort();
    return pair.join('__');
  }

  static Map<String, dynamic>? _tryDecodeJsonMap(String raw) {
    final trimmed = raw.trimLeft();
    if (!trimmed.startsWith('{')) return null;
    try {
      final decoded = jsonDecode(trimmed);
      if (decoded is Map) {
        return Map<String, dynamic>.from(decoded);
      }
    } catch (_) {}
    return null;
  }

  static bool isImageMessage(String msg, {String? type}) {
    if (type == 'image') return true;
    return parseImageMessage(msg, type: type) != null;
  }

  static bool isVoiceMessage(String msg, {String? type}) {
    if (type == 'audio' || type == 'voice') return true;
    return parseVoiceMessage(msg, type: type) != null;
  }

  static ParsedVoiceMessage? parseVoiceMessage(String raw, {String? type}) {
    final json = _tryDecodeJsonMap(raw);
    if (json != null) {
      final url = json['audio_url']?.toString().trim() ?? '';
      if (url.isNotEmpty) {
        final dur = int.tryParse(json['dur']?.toString() ?? '') ?? 0;
        final rawWf = json['wf'];
        final wf = <int>[];
        if (rawWf is List) {
          for (final item in rawWf) {
            final v = int.tryParse(item.toString());
            if (v != null) wf.add(v.clamp(10, 100));
          }
        }
        return ParsedVoiceMessage(
          audioUrl: url,
          durationSeconds: dur.clamp(0, 3600),
          waveform: wf,
        );
      }
    }
    if (type == 'audio' || type == 'voice') {
      final trimmed = raw.trim();
      if (trimmed.startsWith('http://') || trimmed.startsWith('https://')) {
        return ParsedVoiceMessage(audioUrl: trimmed, durationSeconds: 0);
      }
    }
    return null;
  }

  static String encodeVoiceMessage(
    String audioUrl,
    int durationSeconds, {
    List<int>? waveform,
  }) {
    return jsonEncode({
      'audio_url': audioUrl,
      'dur': durationSeconds,
      if (waveform != null && waveform.isNotEmpty) 'wf': waveform,
    });
  }

  static String formatDuration(int totalSeconds) {
    final s = totalSeconds.clamp(0, 35999);
    final mins = s ~/ 60;
    final secs = s % 60;
    return '$mins:${secs.toString().padLeft(2, '0')}';
  }

  static bool isReplyMessage(String msg, {String? type}) {
    if (type == 'reply') return true;
    final json = _tryDecodeJsonMap(msg);
    if (json != null && json.containsKey('body')) return true;
    return msg.contains('rpy');
  }

  /// Parses structured image JSON `{"url": ..., "caption": ...}`, plain URL
  /// when `type == 'image'`, or legacy `<secretMarker><url>cpn<caption>`.
  static ParsedImageMessage? parseImageMessage(String raw, {String? type}) {
    final json = _tryDecodeJsonMap(raw);
    if (json != null) {
      final url = json['url']?.toString().trim() ?? '';
      if (url.isNotEmpty) {
        return ParsedImageMessage(
          imageUrl: url,
          caption: json['caption']?.toString().trim() ?? '',
          isSavedWisp: json['saved_wisp'] == true,
        );
      }
    }

    if (type == 'image') {
      final trimmed = raw.trim();
      if (trimmed.startsWith('http://') || trimmed.startsWith('https://')) {
        return ParsedImageMessage(imageUrl: trimmed, caption: '');
      }
    }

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

  static String encodeImageMessage(
    String url,
    String caption, {
    bool savedWisp = false,
  }) {
    final trimmedCaption = caption.trim();
    return jsonEncode({
      'url': url,
      if (trimmedCaption.isNotEmpty) 'caption': trimmedCaption,
      if (savedWisp) 'saved_wisp': true,
    });
  }

  /// Parses structured reply JSON `{"sender": ..., "quoted": ..., "body": ...}`
  /// or legacy `<senderName> rpy <quotedMsg> rpy <replyText>`.
  static ParsedReplyMessage parseReplyMessage(String raw) {
    final json = _tryDecodeJsonMap(raw);
    if (json != null && json.containsKey('body')) {
      return ParsedReplyMessage(
        senderName: json['sender']?.toString().trim() ?? '',
        quotedBody: json['quoted']?.toString().trim() ?? '',
        replyBody: json['body']?.toString().trim() ?? '',
        replyToId: json['reply_to_id']?.toString(),
        kind: json['kind']?.toString().trim(),
      );
    }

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
    String? replyToId,
    String? kind,
  }) {
    final img = parseImageMessage(originalMsg);
    final quotedPayload = img != null
        ? encodeImageMessage(img.imageUrl, img.caption)
        : extractDisplayPreview(originalMsg);
    return jsonEncode({
      'sender': senderName,
      'quoted': quotedPayload,
      'body': replyText,
      if (replyToId != null && replyToId.isNotEmpty) 'reply_to_id': replyToId,
      if (kind != null && kind.isNotEmpty) 'kind': kind,
    });
  }

  static String extractDisplayPreview(String raw, {String? type}) {
    if (isReplyMessage(raw, type: type)) {
      return parseReplyMessage(raw).replyBody;
    }
    final voice = parseVoiceMessage(raw, type: type);
    if (voice != null) {
      return voice.durationSeconds > 0
          ? 'Voice note (${formatDuration(voice.durationSeconds)})'
          : 'Voice note';
    }
    final img = parseImageMessage(raw, type: type);
    if (img != null) {
      return img.caption.isNotEmpty ? img.caption : 'Photo';
    }
    return raw.trim();
  }

  static String formatLastMessagePreview(String raw, {String? type}) {
    if (raw.isEmpty) return 'Send first message';
    final trimmed = raw.trim();
    if (trimmed.startsWith('enc:v1:')) {
      return 'Encrypted message';
    }
    if (trimmed.startsWith('{"_v":1,')) {
      try {
        final decoded = jsonDecode(trimmed);
        if (decoded is Map && decoded['body'] != null) {
          final body = decoded['body'].toString().trim();
          return body.isNotEmpty ? body : 'Disappearing message';
        }
      } catch (_) {}
      return 'Disappearing message';
    }
    if (isReplyMessage(raw, type: type)) {
      final reply = parseReplyMessage(raw);
      final replyImg = parseImageMessage(reply.replyBody);
      if (replyImg != null) {
        return replyImg.caption.isNotEmpty ? replyImg.caption : 'Photo';
      }
      return reply.replyBody.isEmpty ? 'Send first message' : reply.replyBody;
    }
    final voice = parseVoiceMessage(raw, type: type);
    if (voice != null) {
      return voice.durationSeconds > 0
          ? 'Voice note (${formatDuration(voice.durationSeconds)})'
          : 'Voice note';
    }
    final img = parseImageMessage(raw, type: type);
    if (img != null) {
      return img.caption.isNotEmpty ? img.caption : 'Photo';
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
