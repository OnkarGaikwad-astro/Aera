import 'dart:convert';
import 'dart:math';

import 'package:aera/core/constants/app_constants.dart';
import 'package:crypto/crypto.dart';
import 'package:flutter/foundation.dart';
import 'package:hive_flutter/hive_flutter.dart';

/// Pure-Dart authenticated symmetric encryption for per-chat Vault Mode.
/// Wire format: `enc:v1:<iv_b64url>:<mac_b64url>:<ct_b64url>`
/// Uses SHA-256 CTR keystream + HMAC-SHA256 integrity tag so zero extra
/// native plugins are required and it works identically on Android, iOS & Web.
class VaultService {
  VaultService._();
  static final VaultService instance = VaultService._();

  static const _prefix = 'enc:v1:';
  static const _hiveKey = 'vaultChatKeys';

  final ValueNotifier<Map<String, String>> chatKeys =
      ValueNotifier<Map<String, String>>({});

  void loadFromCache() {
    if (!Hive.isBoxOpen(AppConstants.hiveBoxTheme)) return;
    final raw = Hive.box(AppConstants.hiveBoxTheme).get(_hiveKey);
    if (raw is Map) {
      chatKeys.value = raw.map(
        (k, v) => MapEntry(k.toString(), v.toString()),
      );
    }
  }

  String? getPassphrase(String chatId) {
    final val = chatKeys.value[chatId];
    if (val == null || val.isEmpty) return null;
    return val;
  }

  bool isEnabled(String chatId) => getPassphrase(chatId) != null;

  void setPassphrase(String chatId, String passphrase) {
    final clean = passphrase.trim();
    final next = Map<String, String>.from(chatKeys.value);
    if (clean.isEmpty) {
      next.remove(chatId);
    } else {
      next[chatId] = clean;
    }
    chatKeys.value = next;
    if (Hive.isBoxOpen(AppConstants.hiveBoxTheme)) {
      Hive.box(AppConstants.hiveBoxTheme).put(_hiveKey, next);
    }
  }

  void disable(String chatId) => setPassphrase(chatId, '');

  static bool isEncrypted(String raw) => raw.trim().startsWith(_prefix);

  static Uint8List _deriveKey(String chatId, String passphrase) {
    final material = utf8.encode('aera-vault-v1|$chatId|$passphrase');
    final digest = sha256.convert(material);
    return Uint8List.fromList(digest.bytes);
  }

  static Uint8List _keystreamXor(
    Uint8List key,
    Uint8List iv,
    Uint8List input,
  ) {
    final out = Uint8List(input.length);
    var offset = 0;
    var counter = 0;
    while (offset < input.length) {
      final counterBytes = Uint8List(4)
        ..buffer.asByteData().setUint32(0, counter, Endian.big);
      final blockInput = Uint8List(iv.length + 4)
        ..setRange(0, iv.length, iv)
        ..setRange(iv.length, iv.length + 4, counterBytes);
      final block = Hmac(sha256, key).convert(blockInput).bytes;
      for (var i = 0; i < block.length && offset < input.length; i++, offset++) {
        out[offset] = input[offset] ^ block[i];
      }
      counter++;
    }
    return out;
  }

  String encrypt(String chatId, String plainText) {
    final pass = getPassphrase(chatId);
    if (pass == null || plainText.isEmpty) return plainText;
    final key = _deriveKey(chatId, pass);
    final rng = Random.secure();
    final iv = Uint8List.fromList(List.generate(12, (_) => rng.nextInt(256)));
    final ptBytes = Uint8List.fromList(utf8.encode(plainText));
    final ctBytes = _keystreamXor(key, iv, ptBytes);

    final macInput = Uint8List(iv.length + ctBytes.length)
      ..setRange(0, iv.length, iv)
      ..setRange(iv.length, iv.length + ctBytes.length, ctBytes);
    final mac = Hmac(sha256, key).convert(macInput).bytes.sublist(0, 16);

    final ivStr = base64UrlEncode(iv);
    final macStr = base64UrlEncode(mac);
    final ctStr = base64UrlEncode(ctBytes);
    return '$_prefix$ivStr:$macStr:$ctStr';
  }

  /// Returns decrypted plaintext, or `null` if locked / wrong passphrase / tampered.
  String? tryDecrypt(String chatId, String raw) {
    final trimmed = raw.trim();
    if (!trimmed.startsWith(_prefix)) return trimmed;
    final pass = getPassphrase(chatId);
    if (pass == null) return null;

    final parts = trimmed.substring(_prefix.length).split(':');
    if (parts.length != 3) return null;

    try {
      final iv = base64Url.decode(base64Url.normalize(parts[0]));
      final mac = base64Url.decode(base64Url.normalize(parts[1]));
      final ct = base64Url.decode(base64Url.normalize(parts[2]));
      final key = _deriveKey(chatId, pass);

      final macInput = Uint8List(iv.length + ct.length)
        ..setRange(0, iv.length, iv)
        ..setRange(iv.length, iv.length + ct.length, ct);
      final expected =
          Hmac(sha256, key).convert(macInput).bytes.sublist(0, 16);

      if (mac.length != expected.length) return null;
      var diff = 0;
      for (var i = 0; i < mac.length; i++) {
        diff |= mac[i] ^ expected[i];
      }
      if (diff != 0) return null;

      final ptBytes = _keystreamXor(key, Uint8List.fromList(iv), Uint8List.fromList(ct));
      return utf8.decode(ptBytes);
    } catch (_) {
      return null;
    }
  }
}
