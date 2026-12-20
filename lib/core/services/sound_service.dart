import 'package:aera/core/services/app_state.dart';
import 'package:audioplayers/audioplayers.dart';
import 'package:flutter/foundation.dart';

class SoundService {
  SoundService._() {
    if (!kIsWeb) {
      _sendPlayer.setPlayerMode(PlayerMode.lowLatency);
      _receivePlayer.setPlayerMode(PlayerMode.lowLatency);
    }
  }

  static final SoundService instance = SoundService._();

  final AudioPlayer _sendPlayer = AudioPlayer();
  final AudioPlayer _receivePlayer = AudioPlayer();

  Future<void> playSendPop() async {
    if (!AppState.instance.soundEnabled.value) return;
    try {
      await _sendPlayer.stop();
      await _sendPlayer.play(
        AssetSource('sounds/happy-pop-3.mp3'),
        volume: 1.0,
      );
    } catch (_) {}
  }

  Future<void> playReceive() async {
    if (!AppState.instance.soundEnabled.value) return;
    try {
      await _receivePlayer.stop();
      await _receivePlayer.play(
        AssetSource('sounds/receive.mp3'),
        volume: 1.0,
      );
    } catch (_) {}
  }
}
