import 'dart:async';
import 'dart:convert';
import 'dart:math' as math;
import 'dart:ui';

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/call_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:aera/widgets/common/wallpaper_background.dart';
import 'package:aera/widgets/common/wallpaper_picker_sheet.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:http/http.dart' as http;
import 'package:lottie/lottie.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

class _PeerLiveState {
  final String email;
  final String name;
  final String avatarUrl;
  String text = '';
  bool isTyping = false;
  Timer? typingTimer;

  _PeerLiveState({
    required this.email,
    required this.name,
    required this.avatarUrl,
  });

  void dispose() {
    typingTimer?.cancel();
    typingTimer = null;
  }
}

class _DrawStroke {
  final String id;
  final String owner;
  final int colorValue;
  final double width;
  final bool isEraser;
  final List<Offset> points; // Normalized 0.0..1.0

  _DrawStroke({
    required this.id,
    required this.owner,
    required this.colorValue,
    required this.width,
    this.isEraser = false,
    List<Offset>? points,
  }) : points = points ?? [];

  Map<String, dynamic> toJson() => {
        'id': id,
        'from': owner,
        'color': colorValue,
        'width': width,
        'eraser': isEraser,
        'points': points
            .map((p) => [
                  double.parse(p.dx.toStringAsFixed(4)),
                  double.parse(p.dy.toStringAsFixed(4)),
                ])
            .toList(),
      };

  static _DrawStroke? fromJson(Map<String, dynamic> map) {
    final id = map['id']?.toString() ?? '';
    if (id.isEmpty) return null;
    final rawPts = map['points'];
    final pts = <Offset>[];
    if (rawPts is List) {
      for (final item in rawPts) {
        if (item is List && item.length >= 2) {
          final dx = (item[0] as num?)?.toDouble() ?? 0;
          final dy = (item[1] as num?)?.toDouble() ?? 0;
          pts.add(Offset(dx.clamp(0.0, 1.0), dy.clamp(0.0, 1.0)));
        }
      }
    }
    return _DrawStroke(
      id: id,
      owner: map['from']?.toString() ?? '',
      colorValue: (map['color'] as num?)?.toInt() ?? 0xFFFFFFFF,
      width: ((map['width'] as num?)?.toDouble() ?? 4.0).clamp(1.5, 24.0),
      isEraser: map['eraser'] == true,
      points: pts,
    );
  }
}

class _FloatingReaction {
  final String id;
  final String emoji;
  final double startXFraction;
  final AnimationController controller;

  _FloatingReaction({
    required this.id,
    required this.emoji,
    required this.startXFraction,
    required this.controller,
  });
}

class LiveTypePage extends StatefulWidget {
  final String chatId;
  final String title;
  final String avatarUrl;
  final bool isGroup;

  const LiveTypePage({
    super.key,
    required this.chatId,
    required this.title,
    required this.avatarUrl,
    this.isGroup = false,
  });

  @override
  State<LiveTypePage> createState() => _LiveTypePageState();
}

class _LiveTypePageState extends State<LiveTypePage>
    with TickerProviderStateMixin {
  final TextEditingController _myController = TextEditingController();
  final FocusNode _myFocusNode = FocusNode();
  final GlobalKey _canvasKey = GlobalKey();
  final Map<String, _PeerLiveState> _peers = {};
  final List<_FloatingReaction> _floatingReactions = [];

  static const List<String> _orbitEmojis = ['❤️', '😂', '🔥', '👏', '😮'];

  final List<_DrawStroke> _strokes = [];
  final Map<String, _DrawStroke> _strokeById = {};
  _DrawStroke? _activeStroke;
  DateTime _lastPointSent = DateTime.fromMillisecondsSinceEpoch(0);

  bool _isDrawMode = false;
  bool _isSending = false;
  bool _sentInviteNotification = false;
  int _selectedColor = 0xFF4ABDF1;
  double _selectedWidth = 4.5;
  bool _isEraser = false;

  RealtimeChannel? _channel;
  bool _connected = false;
  bool _cursorVisible = true;
  Timer? _cursorTimer;

  static const List<int> _palette = [
    0xFFF4F5F7,
    0xFF4ABDF1,
    0xFF5BB9A8,
    0xFFE5A93B,
    0xFFE05A5A,
    0xFFA78BFA,
  ];

  static const List<double> _widths = [2.5, 4.5, 8.5];

  String get _myEmail => AuthService.instance.currentEmail ?? '';
  String get _myName => AuthService.instance.currentDisplayName;
  String get _myAvatar => AuthService.instance.currentPhotoUrl;

  @override
  void initState() {
    super.initState();
    _myFocusNode.addListener(_onFocusChanged);
    _cursorTimer = Timer.periodic(const Duration(milliseconds: 550), (_) {
      if (!mounted) return;
      if (!_isDrawMode && _peers.values.any((p) => p.isTyping)) {
        setState(() => _cursorVisible = !_cursorVisible);
      } else if (!_cursorVisible) {
        setState(() => _cursorVisible = true);
      }
    });
    _connectChannel();
  }

  void _onFocusChanged() {
    if (mounted) setState(() {});
  }

  @override
  void dispose() {
    _cursorTimer?.cancel();
    _myFocusNode.removeListener(_onFocusChanged);
    _myController.dispose();
    _myFocusNode.dispose();
    if (_channel != null) {
      try {
        _channel!.sendBroadcastMessage(
          event: 'live_leave',
          payload: {'from': _myEmail},
        );
      } catch (_) {}
      Supabase.instance.client.removeChannel(_channel!);
      _channel = null;
    }
    for (final p in _peers.values) {
      p.dispose();
    }
    _peers.clear();
    for (final r in _floatingReactions) {
      r.controller.dispose();
    }
    _floatingReactions.clear();
    super.dispose();
  }

  void _spawnFloatingReaction(String emoji, {bool broadcast = false}) {
    if (!mounted) return;
    final ctrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1900),
    );
    final rng = math.Random();
    final reaction = _FloatingReaction(
      id: 'rx_${DateTime.now().microsecondsSinceEpoch}_${rng.nextInt(999)}',
      emoji: emoji,
      startXFraction: 0.18 + rng.nextDouble() * 0.64,
      controller: ctrl,
    );
    setState(() => _floatingReactions.add(reaction));
    ctrl.addStatusListener((status) {
      if (status == AnimationStatus.completed) {
        if (mounted) {
          setState(() => _floatingReactions.remove(reaction));
        }
        ctrl.dispose();
      }
    });
    ctrl.forward();
    if (broadcast) {
      HapticFeedback.selectionClick();
      _channel?.sendBroadcastMessage(
        event: 'live_reaction',
        payload: {'from': _myEmail, 'emoji': emoji},
      );
    }
  }

  Future<void> _toggleOrbitVoiceCall() async {
    final active = CallService.instance.session.value;
    if (active.isActive && active.chatId == widget.chatId) {
      await CallService.instance.endCall();
      return;
    }
    if (widget.isGroup) {
      final grp = AppState.instance.findContactByChatId(widget.chatId);
      final rawMembers = grp?['members'] as List? ?? const [];
      await CallService.instance.startGroupCall(
        chatId: widget.chatId,
        groupName: widget.title,
        groupAvatarUrl: widget.avatarUrl,
        memberEmails: rawMembers.map((e) => e.toString()).toList(),
      );
    } else {
      final peer = _resolvePeerEmail();
      if (peer.isEmpty) return;
      await CallService.instance.startDirectCall(
        chatId: widget.chatId,
        peerEmail: peer,
        peerName: widget.title,
        peerAvatarUrl: widget.avatarUrl,
      );
    }
  }

  void _connectChannel() {
    final db = Supabase.instance.client;
    final ch = db.channel('live_type:${widget.chatId}');
    ch
        .onBroadcast(
          event: 'live_join',
          callback: (payload) {
            final from = payload['from']?.toString() ?? '';
            if (from.isEmpty || from == _myEmail) return;
            _ensurePeer(payload);
            if (_myController.text.isNotEmpty) {
              _broadcastText(_myController.text);
            } else {
              _channel?.sendBroadcastMessage(
                event: 'live_presence',
                payload: {
                  'from': _myEmail,
                  'name': _myName,
                  'avatar': _myAvatar,
                },
              );
            }
            if (_strokes.isNotEmpty) {
              final recent = _strokes.length > 40
                  ? _strokes.sublist(_strokes.length - 40)
                  : _strokes;
              _channel?.sendBroadcastMessage(
                event: 'draw_sync',
                payload: {
                  'from': _myEmail,
                  'strokes': recent.map((s) => s.toJson()).toList(),
                },
              );
            }
          },
        )
        .onBroadcast(
          event: 'live_presence',
          callback: (payload) {
            final from = payload['from']?.toString() ?? '';
            if (from.isEmpty || from == _myEmail) return;
            _ensurePeer(payload);
          },
        )
        .onBroadcast(
          event: 'live_text',
          callback: (payload) {
            final from = payload['from']?.toString() ?? '';
            if (from.isEmpty || from == _myEmail) return;
            final text = payload['text']?.toString() ?? '';
            final peer = _ensurePeer(payload);
            peer.text = text;
            peer.isTyping = true;
            peer.typingTimer?.cancel();
            peer.typingTimer = Timer(const Duration(milliseconds: 1400), () {
              if (!mounted) return;
              setState(() => peer.isTyping = false);
            });
            if (mounted) setState(() {});
          },
        )
        .onBroadcast(
          event: 'live_clear',
          callback: (payload) {
            final from = payload['from']?.toString() ?? '';
            if (from.isEmpty || from == _myEmail) return;
            final peer = _ensurePeer(payload);
            peer.text = '';
            peer.isTyping = false;
            peer.typingTimer?.cancel();
            if (mounted) setState(() {});
          },
        )
        .onBroadcast(
          event: 'draw_stroke_start',
          callback: (payload) {
            final from = payload['from']?.toString() ?? '';
            final id = payload['id']?.toString() ?? '';
            if (from.isEmpty || from == _myEmail || id.isEmpty) return;
            _ensurePeer(payload);
            final x = ((payload['x'] as num?)?.toDouble() ?? 0).clamp(0.0, 1.0);
            final y = ((payload['y'] as num?)?.toDouble() ?? 0).clamp(0.0, 1.0);
            final stroke = _DrawStroke(
              id: id,
              owner: from,
              colorValue: (payload['color'] as num?)?.toInt() ?? 0xFFFFFFFF,
              width: ((payload['width'] as num?)?.toDouble() ?? 4.0)
                  .clamp(1.5, 24.0),
              isEraser: payload['eraser'] == true,
              points: [Offset(x, y)],
            );
            _strokes.add(stroke);
            _strokeById[id] = stroke;
            if (mounted) setState(() {});
          },
        )
        .onBroadcast(
          event: 'draw_stroke_point',
          callback: (payload) {
            final from = payload['from']?.toString() ?? '';
            final id = payload['id']?.toString() ?? '';
            if (from.isEmpty || from == _myEmail || id.isEmpty) return;
            final stroke = _strokeById[id];
            if (stroke == null) return;
            final x = ((payload['x'] as num?)?.toDouble() ?? 0).clamp(0.0, 1.0);
            final y = ((payload['y'] as num?)?.toDouble() ?? 0).clamp(0.0, 1.0);
            stroke.points.add(Offset(x, y));
            if (mounted) setState(() {});
          },
        )
        .onBroadcast(
          event: 'draw_sync',
          callback: (payload) {
            final from = payload['from']?.toString() ?? '';
            if (from.isEmpty || from == _myEmail) return;
            final raw = payload['strokes'];
            if (raw is! List) return;
            var added = false;
            for (final item in raw) {
              if (item is! Map) continue;
              final parsed =
                  _DrawStroke.fromJson(Map<String, dynamic>.from(item));
              if (parsed != null && !_strokeById.containsKey(parsed.id)) {
                _strokes.add(parsed);
                _strokeById[parsed.id] = parsed;
                added = true;
              }
            }
            if (added && mounted) setState(() {});
          },
        )
        .onBroadcast(
          event: 'draw_undo',
          callback: (payload) {
            final id = payload['id']?.toString() ?? '';
            if (id.isEmpty) return;
            final removed = _strokeById.remove(id);
            if (removed != null) {
              _strokes.remove(removed);
              if (mounted) setState(() {});
            }
          },
        )
        .onBroadcast(
          event: 'draw_clear',
          callback: (payload) {
            final from = payload['from']?.toString() ?? '';
            if (from == _myEmail) return;
            _strokes.clear();
            _strokeById.clear();
            if (mounted) setState(() {});
          },
        )
        .onBroadcast(
          event: 'live_reaction',
          callback: (payload) {
            final from = payload['from']?.toString() ?? '';
            final emoji = payload['emoji']?.toString() ?? '';
            if (from == _myEmail || emoji.isEmpty) return;
            _spawnFloatingReaction(emoji, broadcast: false);
          },
        )
        .onBroadcast(
          event: 'live_leave',
          callback: (payload) {
            final from = payload['from']?.toString() ?? '';
            final removed = _peers.remove(from);
            removed?.dispose();
            if (mounted) setState(() {});
          },
        )
        .subscribe((status, _) {
          if (!mounted) return;
          final ready = status == RealtimeSubscribeStatus.subscribed;
          setState(() => _connected = ready);
          if (ready) {
            ch.sendBroadcastMessage(
              event: 'live_join',
              payload: {
                'from': _myEmail,
                'name': _myName,
                'avatar': _myAvatar,
              },
            );
          }
        });

    _channel = ch;
  }

  _PeerLiveState _ensurePeer(Map<String, dynamic> payload) {
    final from = payload['from']?.toString() ?? '';
    final existing = _peers[from];
    if (existing != null) return existing;
    final peer = _PeerLiveState(
      email: from,
      name: payload['name']?.toString() ?? from.split('@').first,
      avatarUrl:
          payload['avatar']?.toString() ?? AppConstants.defaultAvatarUrl,
    );
    _peers[from] = peer;
    if (mounted) setState(() {});
    return peer;
  }

  Future<void> _notifyPeerIfNeeded({required bool isDrawing}) async {
    if (_sentInviteNotification || _peers.isNotEmpty || _myEmail.isEmpty) {
      return;
    }
    _sentInviteNotification = true;

    final bodyText = isDrawing
        ? '$_myName started Live Draw — tap to join'
        : '$_myName started Live Type — tap to join';
    final extraData = {
      'event': 'live_type_invite',
      'chat_id': widget.chatId,
      'is_group': widget.isGroup.toString(),
      'sender_id': _myEmail,
      'sender_name': _myName,
      'sender_pic': _myAvatar,
    };

    try {
      if (widget.isGroup) {
        await http.post(
          Uri.parse(AppConstants.notificationServerUrl),
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode({
            'topic': widget.chatId,
            'title': widget.title,
            'body': bodyText,
            'send_id': widget.chatId,
            'chat_id': widget.chatId,
            'sender_id': _myEmail,
            'sender_name': _myName,
            'sender_pic': widget.avatarUrl,
            'extra_data': extraData,
          }),
        );
        return;
      }

      final peer = _resolvePeerEmail();
      if (peer.isEmpty) return;
      final tokens = await chatApi.getUserTokens(peer);
      await Future.wait(
        tokens.map(
          (tok) => http.post(
            Uri.parse(AppConstants.notificationServerUrl),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({
              'token': tok,
              'title': _myName,
              'body': bodyText,
              'send_id': _myEmail,
              'chat_id': widget.chatId,
              'sender_id': _myEmail,
              'sender_name': _myName,
              'sender_pic': _myAvatar,
              'extra_data': extraData,
            }),
          ),
        ),
      );
    } catch (_) {}
  }

  void _broadcastText(String text) {
    if (text.trim().isNotEmpty) {
      unawaited(_notifyPeerIfNeeded(isDrawing: false));
    }
    _channel?.sendBroadcastMessage(
      event: 'live_text',
      payload: {
        'from': _myEmail,
        'name': _myName,
        'avatar': _myAvatar,
        'text': text,
        'ts': DateTime.now().millisecondsSinceEpoch,
      },
    );
  }

  void _clearMyText() {
    HapticFeedback.selectionClick();
    _myController.clear();
    setState(() {});
    _channel?.sendBroadcastMessage(
      event: 'live_clear',
      payload: {
        'from': _myEmail,
        'name': _myName,
        'avatar': _myAvatar,
      },
    );
  }

  void _onDrawStart(DragStartDetails details, Size size) {
    if (size.width <= 0 || size.height <= 0) return;
    final nx = (details.localPosition.dx / size.width).clamp(0.0, 1.0);
    final ny = (details.localPosition.dy / size.height).clamp(0.0, 1.0);
    final id =
        '${_myEmail.hashCode}_${DateTime.now().microsecondsSinceEpoch}';
    final width = _isEraser ? 18.0 : _selectedWidth;
    final stroke = _DrawStroke(
      id: id,
      owner: _myEmail,
      colorValue: _selectedColor,
      width: width,
      isEraser: _isEraser,
      points: [Offset(nx, ny)],
    );
    setState(() {
      _activeStroke = stroke;
      _strokes.add(stroke);
      _strokeById[id] = stroke;
    });
    _channel?.sendBroadcastMessage(
      event: 'draw_stroke_start',
      payload: {
        'id': id,
        'from': _myEmail,
        'name': _myName,
        'avatar': _myAvatar,
        'color': _selectedColor,
        'width': width,
        'eraser': _isEraser,
        'x': double.parse(nx.toStringAsFixed(4)),
        'y': double.parse(ny.toStringAsFixed(4)),
      },
    );
    unawaited(_notifyPeerIfNeeded(isDrawing: true));
  }

  void _onDrawUpdate(DragUpdateDetails details, Size size) {
    final stroke = _activeStroke;
    if (stroke == null || size.width <= 0 || size.height <= 0) return;
    final nx = (details.localPosition.dx / size.width).clamp(0.0, 1.0);
    final ny = (details.localPosition.dy / size.height).clamp(0.0, 1.0);
    if (stroke.points.isNotEmpty) {
      final last = stroke.points.last;
      if ((Offset(nx, ny) - last).distance < 0.004) return;
    }
    setState(() {
      stroke.points.add(Offset(nx, ny));
    });
    final now = DateTime.now();
    if (now.difference(_lastPointSent).inMilliseconds >= 16) {
      _lastPointSent = now;
      _channel?.sendBroadcastMessage(
        event: 'draw_stroke_point',
        payload: {
          'id': stroke.id,
          'from': _myEmail,
          'x': double.parse(nx.toStringAsFixed(4)),
          'y': double.parse(ny.toStringAsFixed(4)),
        },
      );
    }
  }

  void _onDrawEnd(DragEndDetails _) {
    _activeStroke = null;
  }

  void _undoMyLastStroke() {
    final idx = _strokes.lastIndexWhere((s) => s.owner == _myEmail);
    if (idx == -1) return;
    HapticFeedback.selectionClick();
    final removed = _strokes.removeAt(idx);
    _strokeById.remove(removed.id);
    setState(() {});
    _channel?.sendBroadcastMessage(
      event: 'draw_undo',
      payload: {'from': _myEmail, 'id': removed.id},
    );
  }

  void _clearCanvas() {
    if (_strokes.isEmpty) return;
    HapticFeedback.mediumImpact();
    setState(() {
      _strokes.clear();
      _strokeById.clear();
    });
    _channel?.sendBroadcastMessage(
      event: 'draw_clear',
      payload: {'from': _myEmail},
    );
  }

  Future<void> _copyText(String text, String label) async {
    if (text.trim().isEmpty) return;
    HapticFeedback.selectionClick();
    await Clipboard.setData(ClipboardData(text: text));
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('$label copied'),
        duration: const Duration(seconds: 1),
      ),
    );
  }

  String _resolvePeerEmail() {
    if (widget.isGroup || !widget.chatId.contains('__')) return '';
    return widget.chatId
        .split('__')
        .firstWhere((e) => e != _myEmail, orElse: () => '');
  }

  Future<void> _sendToChat(String msg, {required String type}) async {
    if (_myEmail.isEmpty || msg.trim().isEmpty) return;
    if (widget.isGroup) {
      await chatApi.addMessageGrp(
        _myEmail,
        widget.chatId,
        widget.title,
        msg,
        type,
        false,
      );
    } else {
      final peer = _resolvePeerEmail();
      if (peer.isEmpty) return;
      await chatApi.addMessageFast(
        _myEmail,
        peer,
        msg,
        widget.chatId,
        type,
      );
    }
  }

  Future<void> _sendTextToChat() async {
    final text = _myController.text.trim();
    if (text.isEmpty || _isSending) return;
    HapticFeedback.mediumImpact();
    setState(() => _isSending = true);
    try {
      await _sendToChat(text, type: 'message');
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Message sent to chat'),
          duration: Duration(seconds: 1),
        ),
      );
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Failed to send message: $e')),
      );
    } finally {
      if (mounted) setState(() => _isSending = false);
    }
  }

  Future<void> _sendDrawingToChat() async {
    if (_strokes.isEmpty || _isSending) return;
    final boundary = _canvasKey.currentContext?.findRenderObject()
        as RenderRepaintBoundary?;
    if (boundary == null) return;

    HapticFeedback.mediumImpact();
    setState(() => _isSending = true);
    try {
      final image = await boundary.toImage(pixelRatio: 2.0);
      final byteData = await image.toByteData(format: ImageByteFormat.png);
      if (byteData == null) return;
      final bytes = byteData.buffer.asUint8List();
      final url = await chatApi.uploadImageBytes(bytes, extension: 'png');
      final encoded = MessageParser.encodeImageMessage(url, '');
      await _sendToChat(encoded, type: 'image');
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Drawing sent to chat'),
          duration: Duration(seconds: 1),
        ),
      );
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Failed to send drawing: $e')),
      );
    } finally {
      if (mounted) setState(() => _isSending = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final peerList = _peers.values.toList();
    final peerCount = peerList.length;
    final hasLiveWall = AppState.instance
        .getEffectiveLiveBackground(widget.chatId)
        .isNotEmpty;
    final appBarFg = (c.isDark || hasLiveWall) ? Colors.white : c.textPrimary;
    final appBarSubFg = (c.isDark || hasLiveWall)
        ? Colors.white.withValues(alpha: 0.78)
        : c.textSecondary;

    return Scaffold(
      extendBodyBehindAppBar: true,
      appBar: AppBar(
        backgroundColor: Colors.transparent,
        foregroundColor: appBarFg,
        elevation: 0,
        scrolledUnderElevation: 0,
        titleSpacing: 0,
        title: Row(
          children: [
            Container(
              width: 38,
              height: 38,
              decoration: BoxDecoration(
                color: c.isDark ? kPrimary : c.surface,
                borderRadius: BorderRadius.circular(11),
                border: Border.all(
                  color: hasLiveWall
                      ? Colors.white.withValues(alpha: 0.25)
                      : c.border,
                  width: 1,
                ),
              ),
              clipBehavior: Clip.antiAlias,
              child: Lottie.asset(
                'assets/lotties/Astronaut.json',
                fit: BoxFit.contain,
                repeat: true,
              ),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: [
                  Text(
                    'Live • ${widget.title}',
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: GoogleFonts.josefinSans(
                      fontSize: 16,
                      fontWeight: FontWeight.w600,
                      color: appBarFg,
                      shadows: hasLiveWall
                          ? const [
                              Shadow(color: Color(0xAA000000), blurRadius: 8),
                            ]
                          : null,
                    ),
                  ),
                  Row(
                    children: [
                      Container(
                        width: 7,
                        height: 7,
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          color: !_connected
                              ? kTextHint
                              : (peerCount > 0
                                  ? const Color(0xFF22A06B)
                                  : kAccent),
                        ),
                      ),
                      const SizedBox(width: 6),
                      Text(
                        !_connected
                            ? 'Connecting…'
                            : (peerCount > 0
                                ? '$peerCount live now'
                                : 'Waiting for ${widget.isGroup ? 'others' : widget.title}…'),
                        style: GoogleFonts.exo2(
                          fontSize: 11.5,
                          color: appBarSubFg,
                          shadows: hasLiveWall
                              ? const [
                                  Shadow(
                                    color: Color(0x99000000),
                                    blurRadius: 6,
                                  ),
                                ]
                              : null,
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ],
        ),
        actions: [
          ValueListenableBuilder<CallSessionState>(
            valueListenable: CallService.instance.session,
            builder: (_, callState, _) {
              final inThisCall =
                  callState.isActive && callState.chatId == widget.chatId;
              return IconButton(
                tooltip: inThisCall ? 'End Voice Call' : 'Start Voice Call',
                onPressed: _toggleOrbitVoiceCall,
                icon: Icon(
                  inThisCall ? Icons.call_end_rounded : Icons.phone_outlined,
                  size: 20,
                  color: inThisCall ? const Color(0xFFD14343) : null,
                ),
              );
            },
          ),
          IconButton(
            tooltip: 'Background',
            onPressed: () {
              showWallpaperPickerSheet(
                context,
                title: 'Live Type & Draw Background',
                currentValue: AppState.instance.liveBackground.value,
                onSelected: AppState.instance.setLiveBackground,
              );
            },
            icon: const Icon(Icons.wallpaper_rounded, size: 20),
          ),
        ],
      ),
      body: ValueListenableBuilder<String>(
        valueListenable: AppState.instance.liveBackground,
        builder: (_, _, _) => WallpaperBackground(
          value: AppState.instance.getEffectiveLiveBackground(widget.chatId),
          scrimOpacity: 0.45,
          child: SafeArea(
            child: Stack(
              children: [
                Center(
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 760),
                child: Padding(
                  padding: const EdgeInsets.fromLTRB(14, 12, 14, 10),
                  child: Column(
                children: [
                  // Clean mode toggle: Type | Draw
                  Container(
                    padding: const EdgeInsets.all(4),
                    decoration: BoxDecoration(
                      color: c.surface,
                      borderRadius: BorderRadius.circular(14),
                      border: Border.all(color: c.border, width: 1),
                    ),
                    child: Row(
                      children: [
                        Expanded(
                          child: _ModeTab(
                            icon: Icons.keyboard_rounded,
                            label: 'Type',
                            selected: !_isDrawMode,
                            onTap: () {
                              HapticFeedback.selectionClick();
                              setState(() => _isDrawMode = false);
                            },
                          ),
                        ),
                        const SizedBox(width: 4),
                        Expanded(
                          child: _ModeTab(
                            icon: Icons.draw_rounded,
                            label: 'Draw',
                            selected: _isDrawMode,
                            onTap: () {
                              HapticFeedback.selectionClick();
                              FocusScope.of(context).unfocus();
                              setState(() => _isDrawMode = true);
                            },
                          ),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 12),
                  Expanded(
                    child: _isDrawMode
                        ? _buildDrawView(c)
                        : _buildTypeView(c, peerList),
                  ),
                  const SizedBox(height: 8),
                  // Compact floating reaction bar for Orbit Room
                  Container(
                    padding:
                        const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                    decoration: BoxDecoration(
                      color: c.surface.withValues(alpha: 0.90),
                      borderRadius: BorderRadius.circular(24),
                      border: Border.all(color: c.border, width: 1),
                    ),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: _orbitEmojis
                          .map(
                            (e) => InkWell(
                              borderRadius: BorderRadius.circular(16),
                              onTap: () =>
                                  _spawnFloatingReaction(e, broadcast: true),
                              child: Padding(
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 10,
                                  vertical: 4,
                                ),
                                child: Text(e,
                                    style: const TextStyle(fontSize: 19)),
                              ),
                            ),
                          )
                          .toList(),
                    ),
                  ),
                ],
              ),
            ),
            ),
            ),
                // Animated floating emoji reactions soaring over the Orbit Room
                if (_floatingReactions.isNotEmpty)
                  Positioned.fill(
                    child: IgnorePointer(
                      child: LayoutBuilder(
                        builder: (_, constraints) {
                          final w = constraints.maxWidth;
                          final h = constraints.maxHeight;
                          return Stack(
                            children: _floatingReactions.map((r) {
                              return AnimatedBuilder(
                                animation: r.controller,
                                builder: (_, _) {
                                  final t = r.controller.value;
                                  final sway =
                                      math.sin(t * math.pi * 3) * 18.0;
                                  final x = (r.startXFraction * w) + sway;
                                  final y = h - 70 - (t * (h * 0.72));
                                  final opacity = t > 0.7
                                      ? ((1 - t) / 0.3).clamp(0.0, 1.0)
                                      : 1.0;
                                  final scale = 0.8 + (t < 0.15 ? t * 2.5 : 0.38);
                                  return Positioned(
                                    left: x - 18,
                                    top: y,
                                    child: Opacity(
                                      opacity: opacity,
                                      child: Transform.scale(
                                        scale: scale,
                                        child: Text(
                                          r.emoji,
                                          style: const TextStyle(fontSize: 30),
                                        ),
                                      ),
                                    ),
                                  );
                                },
                              );
                            }).toList(),
                          );
                        },
                      ),
                    ),
                  ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildDrawView(AppThemeColors c) {
    final hasBg =
        AppState.instance.getEffectiveLiveBackground(widget.chatId).isNotEmpty;
    final canvasBg = hasBg
        ? (c.isDark
            ? const Color(0xFF0A0F1C).withValues(alpha: 0.45)
            : Colors.white.withValues(alpha: 0.72))
        : (c.isDark ? const Color(0xFF0C1324) : Colors.white);
    final hasMyStroke = _strokes.any((s) => s.owner == _myEmail);

    return Column(
      children: [
        Expanded(
          child: Container(
            width: double.infinity,
            decoration: BoxDecoration(
              color: canvasBg,
              borderRadius: BorderRadius.circular(18),
              border: Border.all(color: c.border, width: 1),
            ),
            clipBehavior: Clip.antiAlias,
            child: LayoutBuilder(
              builder: (_, constraints) {
                final size =
                    Size(constraints.maxWidth, constraints.maxHeight);
                return GestureDetector(
                  behavior: HitTestBehavior.opaque,
                  onPanStart: (d) => _onDrawStart(d, size),
                  onPanUpdate: (d) => _onDrawUpdate(d, size),
                  onPanEnd: _onDrawEnd,
                  child: RepaintBoundary(
                    key: _canvasKey,
                    child: ColoredBox(
                      color: canvasBg,
                      child: Stack(
                        fit: StackFit.expand,
                        children: [
                          CustomPaint(
                            painter: _LiveCanvasPainter(
                              strokes: _strokes,
                            ),
                          ),
                          if (_strokes.isEmpty)
                            Center(
                              child: IgnorePointer(
                                child: Column(
                                  mainAxisSize: MainAxisSize.min,
                                  children: [
                                    Icon(
                                      Icons.gesture_rounded,
                                      size: 32,
                                      color: c.textSecondary
                                          .withValues(alpha: 0.45),
                                    ),
                                    const SizedBox(height: 8),
                                    Text(
                                      'Draw together live',
                                      style: GoogleFonts.josefinSans(
                                        fontSize: 15,
                                        color: c.textSecondary
                                            .withValues(alpha: 0.65),
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                            ),
                        ],
                      ),
                    ),
                  ),
                );
              },
            ),
          ),
        ),
        const SizedBox(height: 12),
        // Drawing toolbar
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
          decoration: BoxDecoration(
            color: c.surface,
            borderRadius: BorderRadius.circular(16),
            border: Border.all(color: c.border, width: 1),
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  // Color swatches
                  Row(
                    mainAxisSize: MainAxisSize.min,
                    children: _palette.map((hex) {
                      final active = !_isEraser && _selectedColor == hex;
                      return GestureDetector(
                        onTap: () {
                          HapticFeedback.selectionClick();
                          setState(() {
                            _isEraser = false;
                            _selectedColor = hex;
                          });
                        },
                        child: Container(
                          width: 26,
                          height: 26,
                          margin: const EdgeInsets.only(right: 8),
                          decoration: BoxDecoration(
                            color: Color(hex),
                            borderRadius: BorderRadius.circular(8),
                            border: Border.all(
                              color: active
                                  ? kAccent
                                  : c.border.withValues(alpha: 0.6),
                              width: active ? 2.2 : 1,
                            ),
                          ),
                        ),
                      );
                    }).toList(),
                  ),
                  // Eraser toggle
                  Material(
                    color: _isEraser
                        ? kAccent.withValues(alpha: 0.22)
                        : Colors.transparent,
                    borderRadius: BorderRadius.circular(9),
                    child: InkWell(
                      borderRadius: BorderRadius.circular(9),
                      onTap: () {
                        HapticFeedback.selectionClick();
                        setState(() => _isEraser = !_isEraser);
                      },
                      child: Padding(
                        padding: const EdgeInsets.all(7),
                        child: Icon(
                          Icons.auto_fix_normal_rounded,
                          size: 19,
                          color: _isEraser ? kAccent : c.textSecondary,
                        ),
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              Row(
                children: [
                  // Stroke sizes
                  ..._widths.map((w) {
                    final selected = !_isEraser && _selectedWidth == w;
                    return GestureDetector(
                      onTap: () {
                        HapticFeedback.selectionClick();
                        setState(() {
                          _isEraser = false;
                          _selectedWidth = w;
                        });
                      },
                      child: Container(
                        width: 34,
                        height: 30,
                        margin: const EdgeInsets.only(right: 6),
                        decoration: BoxDecoration(
                          color: selected
                              ? kAccent.withValues(alpha: 0.18)
                              : Colors.transparent,
                          borderRadius: BorderRadius.circular(8),
                          border: Border.all(
                            color: selected ? kAccent : c.border,
                            width: 1,
                          ),
                        ),
                        child: Center(
                          child: Container(
                            width: w + 4,
                            height: w + 4,
                            decoration: BoxDecoration(
                              color: selected
                                  ? Color(_selectedColor)
                                  : c.textSecondary,
                              shape: BoxShape.circle,
                            ),
                          ),
                        ),
                      ),
                    );
                  }),
                  const Spacer(),
                  IconButton(
                    tooltip: 'Undo',
                    visualDensity: VisualDensity.compact,
                    onPressed: hasMyStroke ? _undoMyLastStroke : null,
                    icon: Icon(
                      Icons.undo_rounded,
                      size: 20,
                      color: hasMyStroke
                          ? c.textPrimary
                          : c.textSecondary.withValues(alpha: 0.35),
                    ),
                  ),
                  IconButton(
                    tooltip: 'Clear canvas',
                    visualDensity: VisualDensity.compact,
                    onPressed: _strokes.isNotEmpty ? _clearCanvas : null,
                    icon: Icon(
                      Icons.delete_outline_rounded,
                      size: 20,
                      color: _strokes.isNotEmpty
                          ? const Color(0xFFD14343)
                          : c.textSecondary.withValues(alpha: 0.35),
                    ),
                  ),
                  const SizedBox(width: 4),
                  _SendToChatChip(
                    enabled: _strokes.isNotEmpty && !_isSending,
                    loading: _isSending,
                    onTap: _sendDrawingToChat,
                  ),
                ],
              ),
            ],
          ),
        ),
      ],
    );
  }

  Widget _buildTypeView(AppThemeColors c, List<_PeerLiveState> peerList) {
    return Column(
      children: [
        // Top half: Other user(s) live text updating letter by letter
        Expanded(
          flex: 5,
          child: peerList.isEmpty
              ? _EmptyPeerCard(
                  title: widget.title,
                  isGroup: widget.isGroup,
                  connected: _connected,
                )
              : ListView.separated(
                  itemCount: peerList.length,
                  separatorBuilder: (_, _) => const SizedBox(height: 10),
                  itemBuilder: (_, i) {
                    final p = peerList[i];
                    return _PeerLiveCard(
                      peer: p,
                      showCursor: p.isTyping && _cursorVisible,
                      onCopy: () => _copyText(p.text, "${p.name}'s text"),
                    );
                  },
                ),
        ),
        const SizedBox(height: 12),
        Row(
          children: [
            Expanded(child: Divider(color: c.divider, height: 1)),
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 3),
              decoration: BoxDecoration(
                color: c.surface.withValues(alpha: 0.88),
                borderRadius: BorderRadius.circular(12),
                border: Border.all(color: c.border.withValues(alpha: 0.7)),
              ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Icon(
                    Icons.sync_alt_rounded,
                    size: 13,
                    color: c.isDark ? kAccent : c.buttonBg,
                  ),
                  const SizedBox(width: 5),
                  Text(
                    'LIVE SYNC',
                    style: GoogleFonts.exo2(
                      fontSize: 10.5,
                      fontWeight: FontWeight.w600,
                      letterSpacing: 1.2,
                      color: c.textSecondary,
                    ),
                  ),
                ],
              ),
            ),
            Expanded(child: Divider(color: c.divider, height: 1)),
          ],
        ),
        const SizedBox(height: 12),
        // Bottom half: Your live pad
        Expanded(
          flex: 5,
          child: Container(
            decoration: BoxDecoration(
              color: c.surface,
              borderRadius: BorderRadius.circular(18),
              border: Border.all(
                color: _myFocusNode.hasFocus
                    ? kAccent.withValues(alpha: 0.65)
                    : c.border,
                width: 1,
              ),
            ),
            child: Column(
              children: [
                Padding(
                  padding: const EdgeInsets.fromLTRB(14, 10, 8, 6),
                  child: Row(
                    children: [
                      UserAvatar(
                        imageUrl: _myAvatar,
                        size: 24,
                        borderRadius: 7,
                      ),
                      const SizedBox(width: 8),
                      Text(
                        'You',
                        style: GoogleFonts.josefinSans(
                          fontSize: 14.5,
                          fontWeight: FontWeight.w600,
                          color: c.textPrimary,
                        ),
                      ),
                      const SizedBox(width: 8),
                      Text(
                        '${_myController.text.length} chars',
                        style: GoogleFonts.exo2(
                          fontSize: 11.5,
                          color: c.textSecondary,
                        ),
                      ),
                      const Spacer(),
                      IconButton(
                        tooltip: 'Copy my text',
                        visualDensity: VisualDensity.compact,
                        onPressed: _myController.text.isEmpty
                            ? null
                            : () => _copyText(
                                  _myController.text,
                                  'Your text',
                                ),
                        icon: Icon(
                          Icons.copy_rounded,
                          size: 17,
                          color: _myController.text.isEmpty
                              ? c.textSecondary.withValues(alpha: 0.35)
                              : c.textSecondary,
                        ),
                      ),
                      IconButton(
                        tooltip: 'Clear my text',
                        visualDensity: VisualDensity.compact,
                        onPressed:
                            _myController.text.isEmpty ? null : _clearMyText,
                        icon: Icon(
                          Icons.backspace_outlined,
                          size: 18,
                          color: _myController.text.isEmpty
                              ? c.textSecondary.withValues(alpha: 0.35)
                              : const Color(0xFFD14343),
                        ),
                      ),
                      const SizedBox(width: 4),
                      _SendToChatChip(
                        enabled:
                            _myController.text.trim().isNotEmpty && !_isSending,
                        loading: _isSending,
                        onTap: _sendTextToChat,
                      ),
                    ],
                  ),
                ),
                Divider(height: 1, color: c.divider),
                Expanded(
                  child: TextField(
                    controller: _myController,
                    focusNode: _myFocusNode,
                    expands: true,
                    maxLines: null,
                    minLines: null,
                    textAlignVertical: TextAlignVertical.top,
                    style: GoogleFonts.exo2(
                      fontSize: 16,
                      height: 1.45,
                      color: c.textPrimary,
                    ),
                    decoration: InputDecoration(
                      hintText:
                          'Start typing… every letter appears live on their screen.',
                      hintStyle: GoogleFonts.exo2(
                        fontSize: 14.5,
                        color: c.textSecondary.withValues(alpha: 0.7),
                      ),
                      border: InputBorder.none,
                      contentPadding: const EdgeInsets.all(14),
                    ),
                    onChanged: (val) {
                      setState(() {});
                      _broadcastText(val);
                    },
                  ),
                ),
              ],
            ),
          ),
        ),
      ],
    );
  }
}

class _SendToChatChip extends StatelessWidget {
  final bool enabled;
  final bool loading;
  final VoidCallback onTap;

  const _SendToChatChip({
    required this.enabled,
    required this.loading,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final bg = enabled
        ? (c.isDark ? kAccent : c.buttonBg)
        : c.border.withValues(alpha: 0.45);
    final fg = enabled
        ? (c.isDark ? kBackground : Colors.white)
        : c.textSecondary.withValues(alpha: 0.55);

    return Material(
      color: bg,
      borderRadius: BorderRadius.circular(10),
      child: InkWell(
        borderRadius: BorderRadius.circular(10),
        onTap: enabled ? onTap : null,
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              if (loading)
                SizedBox(
                  width: 13,
                  height: 13,
                  child: CircularProgressIndicator(
                    strokeWidth: 1.8,
                    color: fg,
                  ),
                )
              else
                Icon(Icons.send_rounded, size: 13, color: fg),
              const SizedBox(width: 5),
              Text(
                'Send',
                style: GoogleFonts.exo2(
                  fontSize: 12,
                  fontWeight: FontWeight.w600,
                  color: fg,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _ModeTab extends StatelessWidget {
  final IconData icon;
  final String label;
  final bool selected;
  final VoidCallback onTap;

  const _ModeTab({
    required this.icon,
    required this.label,
    required this.selected,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    return Material(
      color: selected ? c.buttonBg : Colors.transparent,
      borderRadius: BorderRadius.circular(10),
      child: InkWell(
        borderRadius: BorderRadius.circular(10),
        onTap: onTap,
        child: Padding(
          padding: const EdgeInsets.symmetric(vertical: 8),
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              Icon(
                icon,
                size: 16,
                color: selected ? c.buttonFg : c.textSecondary,
              ),
              const SizedBox(width: 7),
              Text(
                label,
                style: GoogleFonts.josefinSans(
                  fontSize: 14,
                  fontWeight: FontWeight.w600,
                  color: selected ? Colors.white : c.textSecondary,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _LiveCanvasPainter extends CustomPainter {
  final List<_DrawStroke> strokes;

  const _LiveCanvasPainter({
    required this.strokes,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final layerRect = Offset.zero & size;
    canvas.saveLayer(layerRect, Paint());
    for (final s in strokes) {
      if (s.points.isEmpty) continue;
      final paint = Paint()
        ..blendMode = s.isEraser ? BlendMode.clear : BlendMode.srcOver
        ..color = s.isEraser ? Colors.transparent : Color(s.colorValue)
        ..strokeWidth = s.width
        ..strokeCap = StrokeCap.round
        ..strokeJoin = StrokeJoin.round
        ..style = PaintingStyle.stroke;

      if (s.points.length == 1) {
        final p = Offset(
          s.points.first.dx * size.width,
          s.points.first.dy * size.height,
        );
        canvas.drawPoints(
          PointMode.points,
          [p],
          paint,
        );
        continue;
      }

      final path = Path()
        ..moveTo(
          s.points.first.dx * size.width,
          s.points.first.dy * size.height,
        );
      for (var i = 1; i < s.points.length - 1; i++) {
        final cur = Offset(
          s.points[i].dx * size.width,
          s.points[i].dy * size.height,
        );
        final next = Offset(
          s.points[i + 1].dx * size.width,
          s.points[i + 1].dy * size.height,
        );
        final mid = Offset((cur.dx + next.dx) / 2, (cur.dy + next.dy) / 2);
        path.quadraticBezierTo(cur.dx, cur.dy, mid.dx, mid.dy);
      }
      final last = s.points.last;
      path.lineTo(last.dx * size.width, last.dy * size.height);
      canvas.drawPath(path, paint);
    }
    canvas.restore();
  }

  @override
  bool shouldRepaint(covariant _LiveCanvasPainter oldDelegate) => true;
}

class _EmptyPeerCard extends StatelessWidget {
  final String title;
  final bool isGroup;
  final bool connected;

  const _EmptyPeerCard({
    required this.title,
    required this.isGroup,
    required this.connected,
  });

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(20),
      decoration: BoxDecoration(
        color: c.surface,
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: c.border, width: 1),
      ),
      child: Column(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          SizedBox(
            width: 96,
            height: 96,
            child: Lottie.asset(
              'assets/lotties/Astronaut.json',
              fit: BoxFit.contain,
              repeat: true,
            ),
          ),
          const SizedBox(height: 6),
          Text(
            connected
                ? 'Ready for live typing'
                : 'Connecting to realtime channel…',
            style: GoogleFonts.josefinSans(
              fontSize: 16,
              fontWeight: FontWeight.w600,
              color: c.textPrimary,
            ),
          ),
          const SizedBox(height: 5),
          Text(
            'When ${isGroup ? 'someone in $title' : title} opens Live Type & Draw, every letter and stroke appears here instantly.',
            textAlign: TextAlign.center,
            style: GoogleFonts.exo2(
              fontSize: 12.5,
              color: c.textSecondary,
              height: 1.4,
            ),
          ),
        ],
      ),
    );
  }
}

class _PeerLiveCard extends StatelessWidget {
  final _PeerLiveState peer;
  final bool showCursor;
  final VoidCallback onCopy;

  const _PeerLiveCard({
    required this.peer,
    required this.showCursor,
    required this.onCopy,
  });

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final hasText = peer.text.isNotEmpty;

    return Container(
      width: double.infinity,
      constraints: const BoxConstraints(minHeight: 150),
      decoration: BoxDecoration(
        color: c.surface,
        borderRadius: BorderRadius.circular(18),
        border: Border.all(
          color: peer.isTyping
              ? kPendingBubbleColor.withValues(alpha: 0.75)
              : c.border,
          width: 1,
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(14, 10, 8, 6),
            child: Row(
              children: [
                UserAvatar(
                  imageUrl: peer.avatarUrl,
                  size: 24,
                  borderRadius: 7,
                ),
                const SizedBox(width: 8),
                Text(
                  peer.name,
                  style: GoogleFonts.josefinSans(
                    fontSize: 14.5,
                    fontWeight: FontWeight.w600,
                    color: c.textPrimary,
                  ),
                ),
                if (peer.isTyping) ...[
                  const SizedBox(width: 8),
                  Text(
                    'typing live…',
                    style: GoogleFonts.exo2(
                      fontSize: 11.5,
                      fontWeight: FontWeight.w600,
                      color: kPendingBubbleColor,
                    ),
                  ),
                ],
                const Spacer(),
                IconButton(
                  tooltip: 'Copy text',
                  visualDensity: VisualDensity.compact,
                  onPressed: hasText ? onCopy : null,
                  icon: Icon(
                    Icons.copy_rounded,
                    size: 17,
                    color: hasText
                        ? c.textSecondary
                        : c.textSecondary.withValues(alpha: 0.35),
                  ),
                ),
              ],
            ),
          ),
          Divider(height: 1, color: c.divider),
          Padding(
            padding: const EdgeInsets.all(14),
            child: SelectableText.rich(
              TextSpan(
                style: GoogleFonts.exo2(
                  fontSize: 16,
                  height: 1.45,
                  color: hasText
                      ? c.textPrimary
                      : c.textSecondary.withValues(alpha: 0.65),
                ),
                children: [
                  TextSpan(
                    text: hasText ? peer.text : 'Listening for keystrokes…',
                  ),
                  if (showCursor)
                    TextSpan(
                      text: '|',
                      style: GoogleFonts.exo2(
                        fontSize: 17,
                        fontWeight: FontWeight.w700,
                        color: kPendingBubbleColor,
                      ),
                    ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}
