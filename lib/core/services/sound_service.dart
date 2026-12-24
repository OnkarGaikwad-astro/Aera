import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/call_service.dart';
import 'package:audioplayers/audioplayers.dart';
import 'package:flutter/foundation.dart';

class SoundService {
  SoundService._() {
    _init();
  }

  static final SoundService instance = SoundService._();

  final AudioPlayer _sendPlayer = AudioPlayer();
  final AudioPlayer _receivePlayer = AudioPlayer();

  bool _sendReady = false;
  bool _receiveReady = false;
  DateTime _lastSendAt = DateTime.fromMillisecondsSinceEpoch(0);
  DateTime _lastReceiveAt = DateTime.fromMillisecondsSinceEpoch(0);

  static const _sendCooldown = Duration(milliseconds: 120);
  static const _receiveCooldown = Duration(milliseconds: 180);

  Future<void> _init() async {
    try {
      if (!kIsWeb) {
        final ctx = AudioContext(
          android: const AudioContextAndroid(
            isSpeakerphoneOn: false,
            stayAwake: false,
            contentType: AndroidContentType.sonification,
            usageType: AndroidUsageType.assistanceSonification,
            audioFocus: AndroidAudioFocus.none,
          ),
        );
        await Future.wait([
          _sendPlayer.setAudioContext(ctx),
          _receivePlayer.setAudioContext(ctx),
          _sendPlayer.setPlayerMode(PlayerMode.lowLatency),
          _receivePlayer.setPlayerMode(PlayerMode.lowLatency),
        ]);
      }
      await Future.wait([
        _sendPlayer.setReleaseMode(ReleaseMode.stop),
        _receivePlayer.setReleaseMode(ReleaseMode.stop),
      ]);
      await _sendPlayer.setSource(AssetSource('sounds/happy-pop-3.mp3'));
      _sendReady = true;
      await _receivePlayer.setSource(AssetSource('sounds/receive.mp3'));
      _receiveReady = true;
    } catch (_) {}
  }

  bool _canPlay() =>
      AppState.instance.soundEnabled.value &&
      !CallService.instance.session.value.isActive;

  Future<void> playSendPop() async {
    if (!_canPlay()) return;
    final now = DateTime.now();
    if (now.difference(_lastSendAt) < _sendCooldown) return;
    _lastSendAt = now;

    try {
      if (_sendReady) {
        await _sendPlayer.seek(Duration.zero);
        await _sendPlayer.resume();
      } else {
        await _sendPlayer.play(
          AssetSource('sounds/happy-pop-3.mp3'),
          volume: 0.9,
        );
      }
    } catch (_) {}
  }

  Future<void> playReceive() async {
    if (!_canPlay()) return;
    final now = DateTime.now();
    if (now.difference(_lastReceiveAt) < _receiveCooldown) return;
    _lastReceiveAt = now;

    try {
      if (_receiveReady) {
        await _receivePlayer.seek(Duration.zero);
        await _receivePlayer.resume();
      } else {
        await _receivePlayer.play(
          AssetSource('sounds/receive.mp3'),
          volume: 0.95,
        );
      }
    } catch (_) {}
  }
}
