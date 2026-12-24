import 'dart:async';
import 'dart:convert';

import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/notification_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_webrtc/flutter_webrtc.dart';
import 'package:http/http.dart' as http;
import 'package:permission_handler/permission_handler.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

enum CallStatus {
  idle,
  outgoingRinging,
  incomingRinging,
  connecting,
  connected,
}

class CallParticipant {
  final String email;
  final String name;
  final String avatarUrl;

  const CallParticipant({
    required this.email,
    required this.name,
    required this.avatarUrl,
  });
}

class CallSessionState {
  final CallStatus status;
  final String callId;
  final String roomId;
  final String chatId;
  final String title;
  final String avatarUrl;
  final bool isGroup;
  final bool isMuted;
  final bool isSpeakerOn;
  final bool isOnHold;
  final int elapsedSeconds;
  final List<CallParticipant> participants;
  final Map<String, dynamic>? pendingIncomingPayload;
  final String debugStatus;

  const CallSessionState({
    this.status = CallStatus.idle,
    this.callId = '',
    this.roomId = '',
    this.chatId = '',
    this.title = '',
    this.avatarUrl = '',
    this.isGroup = false,
    this.isMuted = false,
    this.isSpeakerOn = false,
    this.isOnHold = false,
    this.elapsedSeconds = 0,
    this.participants = const [],
    this.pendingIncomingPayload,
    this.debugStatus = '',
  });

  bool get isActive => status != CallStatus.idle;

  CallSessionState copyWith({
    CallStatus? status,
    String? callId,
    String? roomId,
    String? chatId,
    String? title,
    String? avatarUrl,
    bool? isGroup,
    bool? isMuted,
    bool? isSpeakerOn,
    bool? isOnHold,
    int? elapsedSeconds,
    List<CallParticipant>? participants,
    Map<String, dynamic>? pendingIncomingPayload,
    bool clearIncoming = false,
    String? debugStatus,
  }) {
    return CallSessionState(
      status: status ?? this.status,
      callId: callId ?? this.callId,
      roomId: roomId ?? this.roomId,
      chatId: chatId ?? this.chatId,
      title: title ?? this.title,
      avatarUrl: avatarUrl ?? this.avatarUrl,
      isGroup: isGroup ?? this.isGroup,
      isMuted: isMuted ?? this.isMuted,
      isSpeakerOn: isSpeakerOn ?? this.isSpeakerOn,
      isOnHold: isOnHold ?? this.isOnHold,
      elapsedSeconds: elapsedSeconds ?? this.elapsedSeconds,
      participants: participants ?? this.participants,
      pendingIncomingPayload: clearIncoming
          ? null
          : (pendingIncomingPayload ?? this.pendingIncomingPayload),
      debugStatus: debugStatus ?? this.debugStatus,
    );
  }
}

class CallService {
  CallService._();
  static final CallService instance = CallService._();

  final ValueNotifier<CallSessionState> session = ValueNotifier(
    const CallSessionState(),
  );
  final ValueNotifier<bool> isMinimized = ValueNotifier(false);
  final Map<String, Timer> _disconnectTimers = {};

  void minimizeCall() => isMinimized.value = true;
  void expandCall() => isMinimized.value = false;

  static const List<Map<String, dynamic>> _defaultIceServers = [
    {'urls': 'stun:stun.l.google.com:19302'},
    {'urls': 'stun:stun.relay.metered.ca:80'},
    {
      'urls': 'turn:global.relay.metered.ca:80',
      'username': '6fcf3b0bfc6471d909153cf4',
      'credential': 'vU5/cM6M8m9LnJ7U',
    },
    {
      'urls': 'turn:global.relay.metered.ca:80?transport=tcp',
      'username': '6fcf3b0bfc6471d909153cf4',
      'credential': 'vU5/cM6M8m9LnJ7U',
    },
    {
      'urls': 'turn:global.relay.metered.ca:443',
      'username': '6fcf3b0bfc6471d909153cf4',
      'credential': 'vU5/cM6M8m9LnJ7U',
    },
    {
      'urls': 'turns:global.relay.metered.ca:443?transport=tcp',
      'username': '6fcf3b0bfc6471d909153cf4',
      'credential': 'vU5/cM6M8m9LnJ7U',
    },
  ];

  Future<Map<String, dynamic>> _buildRtcConfig() async {
    return {
      'iceServers': _defaultIceServers,
      'sdpSemantics': 'unified-plan',
    };
  }

  SupabaseClient get _db => Supabase.instance.client;

  RealtimeChannel? _inboxChannel;
  String? _listeningEmail;
  RealtimeChannel? _roomChannel;

  MediaStream? _localStream;
  final Map<String, RTCPeerConnection> _peers = {};
  final Map<String, RTCVideoRenderer> _remoteRenderers = {};
  final Map<String, List<RTCIceCandidate>> _pendingIce = {};
  final Map<String, bool> _remoteDescSet = {};
  final Map<String, CallParticipant> _participantsMap = {};

  Timer? _callTimer;
  Timer? _ringTimeoutTimer;

  String get _myEmail => AuthService.instance.currentEmail ?? '';
  String get _myName => AuthService.instance.currentDisplayName;
  String get _myPic => AuthService.instance.currentPhotoUrl;

  /// Subscribe to the current user's personal call inbox channel.
  void startListeningForIncomingCalls() {
    final email = _myEmail.trim();
    if (email.isEmpty) return;
    if (_listeningEmail == email && _inboxChannel != null) return;

    stopListeningForIncomingCalls();
    _listeningEmail = email;

    final ch = _db.channel('call_inbox:$email');
    ch
        .onBroadcast(
          event: 'incoming_call',
          callback: (payload) => _onIncomingCallBroadcast(payload),
        )
        .onBroadcast(
          event: 'call_cancel',
          callback: (payload) => _onCallCancelBroadcast(payload),
        )
        .subscribe();
    _inboxChannel = ch;
  }

  void stopListeningForIncomingCalls() {
    if (_inboxChannel != null) {
      _db.removeChannel(_inboxChannel!);
      _inboxChannel = null;
    }
    _listeningEmail = null;
  }

  void _onIncomingCallBroadcast(Map<String, dynamic> payload) {
    final callId = payload['call_id']?.toString() ?? '';
    final callerId = payload['caller_id']?.toString() ?? '';
    if (callId.isEmpty || callerId == _myEmail) return;

    // Ignore if already in a call.
    if (session.value.isActive) return;

    final isGroup = payload['is_group'] == true;
    final title = isGroup
        ? (payload['group_name']?.toString() ?? 'Group Call')
        : (payload['caller_name']?.toString() ?? 'Voice Call');
    final avatar = isGroup
        ? (payload['group_pic']?.toString() ?? AppConstants.defaultAvatarUrl)
        : (payload['caller_pic']?.toString() ?? AppConstants.defaultAvatarUrl);

    session.value = CallSessionState(
      status: CallStatus.incomingRinging,
      callId: callId,
      roomId: payload['room_id']?.toString() ?? '',
      chatId: payload['chat_id']?.toString() ?? '',
      title: title,
      avatarUrl: avatar,
      isGroup: isGroup,
      pendingIncomingPayload: Map<String, dynamic>.from(payload),
    );

    if (!kIsWeb &&
        WidgetsBinding.instance.lifecycleState != AppLifecycleState.resumed) {
      unawaited(NotificationService.instance.showIncomingCallPopup(payload));
    }

    _startRingTimeout();
  }

  void handleIncomingCallFromPush(
    Map<String, dynamic> payload, {
    required bool autoAccept,
  }) {
    final callId = payload['call_id']?.toString() ?? '';
    final callerId = payload['caller_id']?.toString() ?? '';
    if (callId.isEmpty || callerId == _myEmail) return;
    if (session.value.callId == callId && session.value.isActive) {
      if (autoAccept && session.value.status == CallStatus.incomingRinging) {
        acceptIncomingCall();
      }
      return;
    }
    if (session.value.isActive) return;

    final isGroup = payload['is_group'] == true ||
        payload['is_group']?.toString() == 'true';
    final title = isGroup
        ? (payload['group_name']?.toString() ?? 'Group Call')
        : (payload['caller_name']?.toString() ?? 'Voice Call');
    final avatar = isGroup
        ? (payload['group_pic']?.toString() ?? AppConstants.defaultAvatarUrl)
        : (payload['caller_pic']?.toString() ?? AppConstants.defaultAvatarUrl);

    session.value = CallSessionState(
      status: CallStatus.incomingRinging,
      callId: callId,
      roomId: payload['room_id']?.toString() ?? '',
      chatId: payload['chat_id']?.toString() ?? '',
      title: title,
      avatarUrl: avatar,
      isGroup: isGroup,
      pendingIncomingPayload: Map<String, dynamic>.from(payload),
    );

    if (autoAccept) {
      unawaited(acceptIncomingCall());
    } else {
      _startRingTimeout();
    }
  }

  void handleCallCancelFromPush(Map<String, dynamic> payload) {
    _onCallCancelBroadcast(payload);
  }

  Future<void> declineCallFromPayload(Map<String, dynamic> payload) async {
    final roomId = payload['room_id']?.toString() ?? '';
    final callId = payload['call_id']?.toString() ?? '';
    if (roomId.isNotEmpty) {
      final ch = _db.channel('call_room:$roomId');
      ch.subscribe((status, _) async {
        if (status == RealtimeSubscribeStatus.subscribed) {
          try {
            await ch.sendBroadcastMessage(
              event: 'call_decline',
              payload: {'from': _myEmail, 'call_id': callId},
            );
          } catch (_) {}
          await _db.removeChannel(ch);
        }
      });
    }
    if (session.value.callId == callId) {
      await _cleanupSession();
    }
  }

  Future<void> _sendCallPush({
    String? targetEmail,
    String? topic,
    required String event,
    required Map<String, dynamic> callPayload,
  }) async {
    try {
      final title = callPayload['is_group'] == true
          ? (callPayload['group_name']?.toString() ?? 'Group Voice Call')
          : (callPayload['caller_name']?.toString() ?? 'Voice Call');
      final body = event == 'call_cancel'
          ? 'Missed voice call'
          : (callPayload['is_group'] == true
              ? 'Incoming group voice call'
              : 'Incoming voice call');

      final extraData = <String, dynamic>{
        'event': event,
        'call_id': callPayload['call_id']?.toString() ?? '',
        'room_id': callPayload['room_id']?.toString() ?? '',
        'chat_id': callPayload['chat_id']?.toString() ?? '',
        'caller_id': callPayload['caller_id']?.toString() ?? '',
        'caller_name': callPayload['caller_name']?.toString() ?? '',
        'caller_pic': callPayload['caller_pic']?.toString() ?? '',
        'is_group': (callPayload['is_group'] == true).toString(),
        'group_name': callPayload['group_name']?.toString() ?? '',
        'group_pic': callPayload['group_pic']?.toString() ?? '',
      };

      if (topic != null && topic.isNotEmpty) {
        await http.post(
          Uri.parse(AppConstants.notificationServerUrl),
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode({
            'topic': topic,
            'title': title,
            'body': body,
            'send_id': callPayload['chat_id']?.toString() ?? topic,
            'chat_id': callPayload['chat_id']?.toString() ?? topic,
            'sender_id': _myEmail,
            'sender_name': _myName,
            'sender_pic': callPayload['group_pic']?.toString() ?? _myPic,
            'extra_data': extraData,
          }),
        );
        return;
      }

      if (targetEmail == null || targetEmail.isEmpty) return;
      final tokens = await chatApi.getUserTokens(targetEmail);
      await Future.wait(
        tokens.map(
          (tok) => http.post(
            Uri.parse(AppConstants.notificationServerUrl),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({
              'token': tok,
              'title': title,
              'body': body,
              'send_id': _myEmail,
              'chat_id': callPayload['chat_id']?.toString() ?? '',
              'sender_id': _myEmail,
              'sender_name': _myName,
              'sender_pic': _myPic,
              'extra_data': extraData,
            }),
          ),
        ),
      );
    } catch (_) {}
  }

  void _onCallCancelBroadcast(Map<String, dynamic> payload) {
    final callId = payload['call_id']?.toString() ?? '';
    final cur = session.value;
    if (!cur.isActive) return;
    final matchesCall = callId.isEmpty || callId == cur.callId;
    if (matchesCall && !cur.isGroup) {
      _cleanupSession();
    } else if (matchesCall && cur.status == CallStatus.incomingRinging) {
      _cleanupSession();
    }
  }

  Future<bool> _ensureMicPermission() async {
    if (kIsWeb) return true;
    final status = await Permission.microphone.request();
    return status.isGranted;
  }

  Future<void> _initLocalAudio() async {
    if (_localStream != null) return;
    try {
      _localStream = await navigator.mediaDevices.getUserMedia({
        'audio': {
          'echoCancellation': true,
          'noiseSuppression': true,
          'autoGainControl': true,
        },
        'video': false,
      });
    } catch (_) {
      _localStream = await navigator.mediaDevices.getUserMedia({
        'audio': true,
        'video': false,
      });
    }
    if (!kIsWeb) {
      try {
        await Helper.setSpeakerphoneOn(session.value.isSpeakerOn);
      } catch (_) {}
    }
  }

  Future<bool> startDirectCall({
    required String chatId,
    required String peerEmail,
    required String peerName,
    required String peerAvatarUrl,
  }) async {
    if (_myEmail.isEmpty || session.value.isActive) return false;
    final granted = await _ensureMicPermission();
    if (!granted) return false;

    final callId =
        'call_${DateTime.now().millisecondsSinceEpoch}_${_myEmail.hashCode}';
    final roomId = chatId;

    session.value = CallSessionState(
      status: CallStatus.outgoingRinging,
      callId: callId,
      roomId: roomId,
      chatId: chatId,
      title: peerName,
      avatarUrl: peerAvatarUrl,
      isGroup: false,
    );

    try {
      await _initLocalAudio();
      await _joinRoom(roomId);
      final payload = {
        'call_id': callId,
        'room_id': roomId,
        'chat_id': chatId,
        'caller_id': _myEmail,
        'caller_name': _myName,
        'caller_pic': _myPic,
        'is_group': false,
      };
      await _sendInboxSignal(peerEmail, 'incoming_call', payload);
      unawaited(
        _sendCallPush(
          targetEmail: peerEmail,
          event: 'incoming_call',
          callPayload: payload,
        ),
      );
      _startRingTimeout();
      return true;
    } catch (e) {
      debugPrint('Failed to start direct call: $e');
      await _cleanupSession();
      return false;
    }
  }

  Future<bool> startGroupCall({
    required String chatId,
    required String groupName,
    required String groupAvatarUrl,
    required List<String> memberEmails,
  }) async {
    if (_myEmail.isEmpty || session.value.isActive) return false;
    final granted = await _ensureMicPermission();
    if (!granted) return false;

    final callId =
        'grpcall_${DateTime.now().millisecondsSinceEpoch}_${_myEmail.hashCode}';
    final roomId = 'grp_$chatId';

    session.value = CallSessionState(
      status: CallStatus.outgoingRinging,
      callId: callId,
      roomId: roomId,
      chatId: chatId,
      title: groupName,
      avatarUrl: groupAvatarUrl,
      isGroup: true,
    );

    try {
      await _initLocalAudio();
      await _joinRoom(roomId);

      final targets = memberEmails
          .map((e) => e.trim())
          .where((e) => e.isNotEmpty && e != _myEmail)
          .toSet();
      final grpPayload = {
        'call_id': callId,
        'room_id': roomId,
        'chat_id': chatId,
        'caller_id': _myEmail,
        'caller_name': _myName,
        'caller_pic': _myPic,
        'is_group': true,
        'group_name': groupName,
        'group_pic': groupAvatarUrl,
      };
      await Future.wait(
        targets.map(
          (email) => _sendInboxSignal(email, 'incoming_call', grpPayload),
        ),
      );
      unawaited(
        _sendCallPush(
          topic: chatId,
          event: 'incoming_call',
          callPayload: grpPayload,
        ),
      );
      _startRingTimeout();
      return true;
    } catch (e) {
      debugPrint('Failed to start group call: $e');
      await _cleanupSession();
      return false;
    }
  }

  Future<bool> acceptIncomingCall() async {
    final current = session.value;
    if (current.status != CallStatus.incomingRinging) return false;
    final granted = await _ensureMicPermission();
    if (!granted) {
      await declineIncomingCall();
      return false;
    }

    _ringTimeoutTimer?.cancel();
    unawaited(NotificationService.instance.cancelIncomingCallNotification());
    session.value = current.copyWith(
      status: CallStatus.connecting,
      clearIncoming: true,
    );

    try {
      await _initLocalAudio();
      await _joinRoom(current.roomId);
      await _roomChannel?.sendBroadcastMessage(
        event: 'call_accept',
        payload: {'from': _myEmail, 'call_id': current.callId},
      );
      return true;
    } catch (e) {
      debugPrint('Failed to accept call: $e');
      await _cleanupSession();
      return false;
    }
  }

  Future<void> declineIncomingCall() async {
    final current = session.value;
    if (current.status != CallStatus.incomingRinging) return;
    final roomId = current.roomId;
    if (roomId.isNotEmpty) {
      final ch = _db.channel('call_room:$roomId');
      ch.subscribe((status, _) async {
        if (status == RealtimeSubscribeStatus.subscribed) {
          await ch.sendBroadcastMessage(
            event: 'call_decline',
            payload: {'from': _myEmail, 'call_id': current.callId},
          );
          await _db.removeChannel(ch);
        }
      });
    }
    await _cleanupSession();
  }

  Future<void> endCall() async {
    final current = session.value;
    if (!current.isActive) return;

    if (!current.isGroup && current.chatId.contains('__')) {
      final parts = current.chatId.split('__');
      final peer = parts.firstWhere((e) => e != _myEmail, orElse: () => '');
      if (peer.isNotEmpty) {
        unawaited(
          _sendInboxSignal(peer, 'call_cancel', {'call_id': current.callId}),
        );
        unawaited(
          _sendCallPush(
            targetEmail: peer,
            event: 'call_cancel',
            callPayload: {
              'call_id': current.callId,
              'chat_id': current.chatId,
              'caller_id': _myEmail,
              'caller_name': _myName,
              'is_group': false,
            },
          ),
        );
      }
    }

    if (_roomChannel != null) {
      try {
        await _roomChannel!.sendBroadcastMessage(
          event: 'room_leave',
          payload: {'from': _myEmail},
        );
      } catch (_) {}
    }

    await _cleanupSession();
  }

  Future<void> toggleMute() async {
    final nextMuted = !session.value.isMuted;
    final tracks = _localStream?.getAudioTracks() ?? const [];
    for (final t in tracks) {
      t.enabled = !nextMuted;
    }
    session.value = session.value.copyWith(isMuted: nextMuted);
  }

  Future<void> toggleSpeaker() async {
    final nextSpeaker = !session.value.isSpeakerOn;
    if (!kIsWeb) {
      try {
        await Helper.setSpeakerphoneOn(nextSpeaker);
      } catch (_) {}
    }
    session.value = session.value.copyWith(isSpeakerOn: nextSpeaker);
  }

  Future<void> toggleHold() async {
    final nextHold = !session.value.isOnHold;
    final localTracks = _localStream?.getAudioTracks() ?? const [];
    for (final t in localTracks) {
      t.enabled = nextHold ? false : !session.value.isMuted;
    }
    for (final r in _remoteRenderers.values) {
      final remoteTracks = r.srcObject?.getAudioTracks() ?? const [];
      for (final t in remoteTracks) {
        t.enabled = !nextHold;
      }
    }
    session.value = session.value.copyWith(isOnHold: nextHold);
  }

  Future<void> _sendInboxSignal(
    String targetEmail,
    String event,
    Map<String, dynamic> payload,
  ) async {
    final completer = Completer<void>();
    final ch = _db.channel('call_inbox:$targetEmail');
    ch.subscribe((status, _) async {
      if (status == RealtimeSubscribeStatus.subscribed) {
        try {
          await ch.sendBroadcastMessage(event: event, payload: payload);
        } catch (_) {}
        await _db.removeChannel(ch);
        if (!completer.isCompleted) completer.complete();
      } else if (status == RealtimeSubscribeStatus.channelError ||
          status == RealtimeSubscribeStatus.timedOut) {
        await _db.removeChannel(ch);
        if (!completer.isCompleted) completer.complete();
      }
    });
    await completer.future.timeout(
      const Duration(seconds: 4),
      onTimeout: () {},
    );
  }

  Future<void> _joinRoom(String roomId) async {
    if (_roomChannel != null) {
      await _db.removeChannel(_roomChannel!);
      _roomChannel = null;
    }

    final completer = Completer<void>();
    final ch = _db.channel('call_room:$roomId');
    debugPrint('[CALL] joining room=$roomId as $_myEmail');
    ch
        .onBroadcast(
          event: 'room_join',
          callback: (payload) {
            debugPrint('[CALL] recv room_join from=${payload['from']}');
            _onPeerJoined(payload, sendWelcome: true);
          },
        )
        .onBroadcast(
          event: 'room_welcome',
          callback: (payload) {
            final to = payload['to']?.toString() ?? '';
            debugPrint(
              '[CALL] recv room_welcome from=${payload['from']} to=$to',
            );
            if (to == _myEmail) {
              _onPeerJoined(payload, sendWelcome: false);
            }
          },
        )
        .onBroadcast(
          event: 'rtc_signal',
          callback: (payload) {
            final type = payload['signal_type']?.toString() ?? '';
            if (type != 'ice') {
              debugPrint(
                '[CALL] recv rtc_signal signal_type=$type from=${payload['from']} to=${payload['to']}',
              );
            }
            _onRtcSignal(payload);
          },
        )
        .onBroadcast(
          event: 'room_leave',
          callback: (payload) => _onPeerLeft(payload),
        )
        .onBroadcast(
          event: 'call_accept',
          callback: (payload) {
            final from = payload['from']?.toString() ?? '';
            debugPrint('[CALL] recv call_accept from=$from');
            if (from.isNotEmpty && from != _myEmail) {
              if (session.value.status == CallStatus.outgoingRinging) {
                _ringTimeoutTimer?.cancel();
                session.value =
                    session.value.copyWith(status: CallStatus.connecting);
              }
              if (!_peers.containsKey(from)) {
                _onPeerJoined(
                  {
                    'from': from,
                    'name': session.value.title,
                    'pic': session.value.avatarUrl,
                  },
                  sendWelcome: true,
                );
              }
            }
          },
        )
        .onBroadcast(
          event: 'call_decline',
          callback: (payload) {
            if (!session.value.isGroup &&
                (session.value.status == CallStatus.outgoingRinging ||
                    session.value.status == CallStatus.connecting)) {
              _cleanupSession();
            }
          },
        )
        .subscribe((status, _) async {
          debugPrint('[CALL] room=$roomId subscribe status=$status');
          if (status == RealtimeSubscribeStatus.subscribed) {
            await ch.sendBroadcastMessage(
              event: 'room_join',
              payload: {
                'from': _myEmail,
                'name': _myName,
                'pic': _myPic,
              },
            );
            if (!completer.isCompleted) completer.complete();
          }
        });

    _roomChannel = ch;
    await completer.future.timeout(
      const Duration(seconds: 6),
      onTimeout: () {},
    );
  }

  Future<void> _onPeerJoined(
    Map<String, dynamic> payload, {
    required bool sendWelcome,
  }) async {
    final peerEmail = payload['from']?.toString() ?? '';
    if (peerEmail.isEmpty || peerEmail == _myEmail) return;

    _participantsMap[peerEmail] = CallParticipant(
      email: peerEmail,
      name: payload['name']?.toString() ?? peerEmail,
      avatarUrl: payload['pic']?.toString() ?? AppConstants.defaultAvatarUrl,
    );
    _syncParticipants();

    if (sendWelcome && _roomChannel != null) {
      await _roomChannel!.sendBroadcastMessage(
        event: 'room_welcome',
        payload: {
          'to': peerEmail,
          'from': _myEmail,
          'name': _myName,
          'pic': _myPic,
        },
      );
    }

    // Deterministic initiator: lexicographically smaller email creates the offer.
    debugPrint(
      '[CALL] peerJoined peer=$peerEmail me=$_myEmail initiator=${_myEmail.compareTo(peerEmail) < 0} hasPeer=${_peers.containsKey(peerEmail)}',
    );
    if (_myEmail.compareTo(peerEmail) < 0 && !_peers.containsKey(peerEmail)) {
      await _createOfferFor(peerEmail);
    }
  }

  Future<RTCPeerConnection> _getOrCreatePeerConnection(
    String peerEmail,
  ) async {
    final existing = _peers[peerEmail];
    if (existing != null) return existing;

    final config = await _buildRtcConfig();
    final pc = await createPeerConnection(config);
    _peers[peerEmail] = pc;
    _remoteDescSet[peerEmail] = false;
    _pendingIce[peerEmail] = [];

    if (_localStream != null) {
      for (final track in _localStream!.getAudioTracks()) {
        await pc.addTrack(track, _localStream!);
      }
    }

    pc.onIceCandidate = (RTCIceCandidate candidate) {
      if ((candidate.candidate ?? '').isEmpty || _roomChannel == null) return;
      _roomChannel!.sendBroadcastMessage(
        event: 'rtc_signal',
        payload: {
          'to': peerEmail,
          'from': _myEmail,
          'signal_type': 'ice',
          'candidate': candidate.candidate,
          'sdpMid': candidate.sdpMid,
          'sdpMLineIndex': candidate.sdpMLineIndex,
        },
      );
    };

    pc.onTrack = (RTCTrackEvent event) async {
      if (event.streams.isNotEmpty) {
        await _attachRemoteStream(peerEmail, event.streams.first);
      }
    };

    pc.onAddStream = (MediaStream stream) async {
      await _attachRemoteStream(peerEmail, stream);
    };

    void setDebug(String msg) {
      debugPrint('[CALL] $msg');
      if (session.value.isActive && session.value.status != CallStatus.connected) {
        session.value = session.value.copyWith(debugStatus: msg);
      }
    }

    pc.onIceConnectionState = (RTCIceConnectionState state) {
      final label = state.name.replaceFirst('RTCIceConnectionState', '');
      setDebug('ICE: $label');
      if (state == RTCIceConnectionState.RTCIceConnectionStateConnected ||
          state == RTCIceConnectionState.RTCIceConnectionStateCompleted) {
        _disconnectTimers.remove(peerEmail)?.cancel();
        _markConnected();
      } else if (state ==
          RTCIceConnectionState.RTCIceConnectionStateDisconnected) {
        _disconnectTimers.remove(peerEmail)?.cancel();
        _disconnectTimers[peerEmail] = Timer(const Duration(seconds: 5), () {
          _disconnectTimers.remove(peerEmail);
          _removePeer(peerEmail);
        });
      } else if (state == RTCIceConnectionState.RTCIceConnectionStateFailed) {
        _disconnectTimers.remove(peerEmail)?.cancel();
        if (_myEmail.compareTo(peerEmail) < 0) {
          _createOfferFor(peerEmail, iceRestart: true);
        } else {
          _removePeer(peerEmail);
        }
      } else if (state == RTCIceConnectionState.RTCIceConnectionStateClosed) {
        _disconnectTimers.remove(peerEmail)?.cancel();
        _removePeer(peerEmail);
      }
    };

    pc.onConnectionState = (RTCPeerConnectionState state) {
      if (state == RTCPeerConnectionState.RTCPeerConnectionStateConnected) {
        _markConnected();
      } else if (state == RTCPeerConnectionState.RTCPeerConnectionStateFailed ||
          state == RTCPeerConnectionState.RTCPeerConnectionStateClosed) {
        _removePeer(peerEmail);
      }
    };

    return pc;
  }

  Future<void> _attachRemoteStream(String peerEmail, MediaStream stream) async {
    var renderer = _remoteRenderers[peerEmail];
    if (renderer == null) {
      renderer = RTCVideoRenderer();
      await renderer.initialize();
      _remoteRenderers[peerEmail] = renderer;
    }
    renderer.srcObject = stream;
    _markConnected();
  }

  Future<void> _createOfferFor(
    String peerEmail, {
    bool iceRestart = false,
    int attempt = 0,
  }) async {
    try {
      final pc = await _getOrCreatePeerConnection(peerEmail);
      final offer = await pc.createOffer(
        iceRestart ? {'iceRestart': true} : const {},
      );
      await pc.setLocalDescription(offer);
      final resp = await _roomChannel?.sendBroadcastMessage(
        event: 'rtc_signal',
        payload: {
          'to': peerEmail,
          'from': _myEmail,
          'signal_type': 'offer',
          'sdp': offer.sdp,
        },
      );
      session.value = session.value.copyWith(
        debugStatus: 'Offer sent (${resp?.name ?? 'null'}, #${attempt + 1})',
      );
      if (attempt < 3) {
        Future.delayed(const Duration(milliseconds: 2500), () {
          if (session.value.isActive &&
              session.value.status != CallStatus.connected &&
              _remoteDescSet[peerEmail] != true &&
              _peers.containsKey(peerEmail)) {
            _roomChannel?.sendBroadcastMessage(
              event: 'rtc_signal',
              payload: {
                'to': peerEmail,
                'from': _myEmail,
                'signal_type': 'offer',
                'sdp': offer.sdp,
              },
            );
            session.value = session.value.copyWith(
              debugStatus: 'Offer resent (#${attempt + 2})',
            );
          }
        });
      }
      session.value = session.value.copyWith(
        debugStatus: 'Offer sent (${resp?.name ?? 'null'}, #${attempt + 1})',
      );
      if (attempt < 3) {
        Future.delayed(const Duration(milliseconds: 2500), () {
          if (session.value.isActive &&
              session.value.status != CallStatus.connected &&
              _remoteDescSet[peerEmail] != true &&
              _peers.containsKey(peerEmail)) {
            _roomChannel?.sendBroadcastMessage(
              event: 'rtc_signal',
              payload: {
                'to': peerEmail,
                'from': _myEmail,
                'signal_type': 'offer',
                'sdp': offer.sdp,
              },
            );
            session.value = session.value.copyWith(
              debugStatus: 'Offer resent (#${attempt + 2})',
            );
          }
        });
      }
    } catch (e) {
      debugPrint('WebRTC createOffer error ($peerEmail): $e');
      session.value = session.value.copyWith(debugStatus: 'Offer err: $e');
    }
  }

  Future<void> _onRtcSignal(Map<String, dynamic> payload) async {
    final to = payload['to']?.toString().trim().toLowerCase() ?? '';
    final from = payload['from']?.toString().trim() ?? '';
    if (to != _myEmail.trim().toLowerCase() || from.isEmpty) return;

    final type = payload['signal_type']?.toString() ?? '';
    try {
      final pc = await _getOrCreatePeerConnection(from);

      if (type == 'offer') {
        session.value = session.value.copyWith(debugStatus: 'Offer received');
        final sdp = payload['sdp']?.toString() ?? '';
        await pc.setRemoteDescription(RTCSessionDescription(sdp, 'offer'));
        _remoteDescSet[from] = true;
        await _flushIceCandidates(from, pc);

        final answer = await pc.createAnswer();
        await pc.setLocalDescription(answer);
        session.value = session.value.copyWith(debugStatus: 'Answer sent');
        await _roomChannel?.sendBroadcastMessage(
          event: 'rtc_signal',
          payload: {
            'to': from,
            'from': _myEmail,
            'signal_type': 'answer',
            'sdp': answer.sdp,
          },
        );
      } else if (type == 'answer') {
        session.value = session.value.copyWith(debugStatus: 'Answer received');
        final sdp = payload['sdp']?.toString() ?? '';
        await pc.setRemoteDescription(RTCSessionDescription(sdp, 'answer'));
        _remoteDescSet[from] = true;
        await _flushIceCandidates(from, pc);
      } else if (type == 'ice') {
        final candStr = payload['candidate']?.toString() ?? '';
        if (candStr.isEmpty) return;
        final rawIdx = payload['sdpMLineIndex'];
        final candidate = RTCIceCandidate(
          candStr,
          payload['sdpMid']?.toString(),
          rawIdx is num ? rawIdx.toInt() : int.tryParse(rawIdx?.toString() ?? ''),
        );
        if (_remoteDescSet[from] == true) {
          await pc.addCandidate(candidate);
        } else {
          (_pendingIce[from] ??= []).add(candidate);
        }
      }
    } catch (e) {
      debugPrint('WebRTC signal error ($type from $from): $e');
    }
  }

  Future<void> _flushIceCandidates(
    String peerEmail,
    RTCPeerConnection pc,
  ) async {
    final list = _pendingIce.remove(peerEmail);
    if (list == null) return;
    for (final c in list) {
      try {
        await pc.addCandidate(c);
      } catch (_) {}
    }
  }

  void _onPeerLeft(Map<String, dynamic> payload) {
    final from = payload['from']?.toString() ?? '';
    if (from.isEmpty) return;
    _removePeer(from);
  }

  Future<void> _removePeer(String peerEmail) async {
    final pc = _peers.remove(peerEmail);
    await pc?.close();
    final renderer = _remoteRenderers.remove(peerEmail);
    renderer?.srcObject = null;
    await renderer?.dispose();
    _pendingIce.remove(peerEmail);
    _remoteDescSet.remove(peerEmail);
    _participantsMap.remove(peerEmail);
    _syncParticipants();

    _disconnectTimers.remove(peerEmail)?.cancel();

    // End 1-to-1 call automatically if the other user left or disconnected.
    if (!session.value.isGroup &&
        (session.value.status == CallStatus.connected ||
            session.value.status == CallStatus.connecting) &&
        _peers.isEmpty) {
      await _cleanupSession();
    }
  }

  void _markConnected() {
    _ringTimeoutTimer?.cancel();
    if (session.value.status != CallStatus.connected) {
      session.value = session.value.copyWith(status: CallStatus.connected);
      _callTimer?.cancel();
      _callTimer = Timer.periodic(const Duration(seconds: 1), (_) {
        if (session.value.status == CallStatus.connected) {
          session.value = session.value.copyWith(
            elapsedSeconds: session.value.elapsedSeconds + 1,
          );
        }
      });
    }
  }

  void _startRingTimeout() {
    _ringTimeoutTimer?.cancel();
    _ringTimeoutTimer = Timer(const Duration(seconds: 45), () {
      final s = session.value.status;
      if (s == CallStatus.outgoingRinging || s == CallStatus.incomingRinging) {
        endCall();
      }
    });
  }

  void _syncParticipants() {
    session.value = session.value.copyWith(
      participants: _participantsMap.values.toList(),
    );
  }

  Future<void> _cleanupSession() async {
    unawaited(NotificationService.instance.cancelIncomingCallNotification());
    isMinimized.value = false;
    for (final t in _disconnectTimers.values) {
      t.cancel();
    }
    _disconnectTimers.clear();
    _callTimer?.cancel();
    _callTimer = null;
    _ringTimeoutTimer?.cancel();
    _ringTimeoutTimer = null;

    for (final pc in _peers.values) {
      try {
        await pc.close();
      } catch (_) {}
    }
    _peers.clear();

    for (final r in _remoteRenderers.values) {
      try {
        r.srcObject = null;
        await r.dispose();
      } catch (_) {}
    }
    _remoteRenderers.clear();

    _pendingIce.clear();
    _remoteDescSet.clear();
    _participantsMap.clear();

    if (_localStream != null) {
      for (final t in _localStream!.getTracks()) {
        try {
          await t.stop();
        } catch (_) {}
      }
      try {
        await _localStream!.dispose();
      } catch (_) {}
      _localStream = null;
    }

    if (_roomChannel != null) {
      try {
        await _db.removeChannel(_roomChannel!);
      } catch (_) {}
      _roomChannel = null;
    }

    session.value = const CallSessionState();
  }

  /// Exposes remote renderers so the active call widget can mount off-screen
  /// RTCVideoViews (required for Web audio playback).
  List<RTCVideoRenderer> get activeRemoteRenderers =>
      _remoteRenderers.values.toList();
}
