import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/media_service.dart';
import 'package:aera/core/services/scheduled_message_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/services/sync_queue_service.dart';
import 'package:aera/screens/auth/login_page.dart';
import 'package:aera/screens/settings/about_developer_page.dart';
import 'package:aera/widgets/common/wallpaper_picker_sheet.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:permission_handler/permission_handler.dart';

class SettingsPage extends StatefulWidget {
  final VoidCallback toggleTheme;

  const SettingsPage({super.key, required this.toggleTheme});

  @override
  State<SettingsPage> createState() => _SettingsPageState();
}

class _SettingsPageState extends State<SettingsPage> {
  final TextEditingController _nameController = TextEditingController();
  final TextEditingController _bioController = TextEditingController();

  bool _isUploadingAvatar = false;
  bool _isSyncing = false;
  String _displayName = '';
  String _bio = '';

  @override
  void initState() {
    super.initState();
    _displayName = AuthService.instance.currentDisplayName;
    _nameController.text = _displayName;
    _loadBio();
  }

  @override
  void dispose() {
    _nameController.dispose();
    _bioController.dispose();
    super.dispose();
  }

  Future<void> _loadBio() async {
    final email = AuthService.instance.currentEmail;
    if (email == null) return;
    final userRow = await chatApi.getUser(email);
    if (!mounted) return;
    final loadedBio = userRow?['bio']?.toString() ?? '';
    setState(() {
      _bio = loadedBio;
      _bioController.text = loadedBio;
    });
  }

  Future<void> _changeAvatar() async {
    final user = AuthService.instance.currentUser;
    final email = user?.email;
    if (user == null || email == null) return;

    HapticFeedback.selectionClick();
    final image = await MediaService.instance.pickImageFromGallery();
    if (image == null) return;

    setState(() => _isUploadingAvatar = true);
    try {
      final url = await MediaService.instance.uploadImageFile(image);
      await user.updatePhotoURL(url);
      await chatApi.updateUserProfilePic(email, url);
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('Profile photo updated')),
        );
      }
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Failed to update photo: $e')),
        );
      }
    } finally {
      if (mounted) setState(() => _isUploadingAvatar = false);
    }
  }

  Future<void> _saveProfile() async {
    final user = AuthService.instance.currentUser;
    final email = user?.email;
    if (user == null || email == null) return;

    final name = _nameController.text.trim();
    final bio = _bioController.text.trim();
    if (name.isEmpty) return;

    setState(() {
      _displayName = name;
      _bio = bio;
    });

    await SyncQueueService.instance.enqueueUpdateProfile(
      email: email,
      name: name,
      bio: bio,
    );

    if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Profile saved'),
          duration: Duration(seconds: 1),
        ),
      );
    }
  }

  Future<void> _syncNow() async {
    if (_isSyncing) return;
    HapticFeedback.selectionClick();
    setState(() => _isSyncing = true);
    try {
      await SyncQueueService.instance.flushQueue();
      final email = AuthService.instance.currentEmail;
      if (email != null) {
        final contacts = await chatApi.getUserContacts(email);
        AppState.instance.updateContacts(contacts);
        final chats = await chatApi.getAllChatsFormatted(email);
        AppState.instance.mergeAllChats(chats);
      }
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('Messages and contacts synced'),
            duration: Duration(seconds: 1),
          ),
        );
      }
    } finally {
      if (mounted) setState(() => _isSyncing = false);
    }
  }

  void _openEditProfileSheet() {
    final c = AppThemeColors.of(context);
    _nameController.text = _displayName;
    _bioController.text = _bio;

    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: c.surface,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(22)),
      ),
      builder: (sheetContext) {
        return Padding(
          padding: EdgeInsets.fromLTRB(
            20,
            14,
            20,
            MediaQuery.of(sheetContext).viewInsets.bottom + 24,
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Center(
                child: Container(
                  width: 38,
                  height: 4,
                  decoration: BoxDecoration(
                    color: c.border,
                    borderRadius: BorderRadius.circular(2),
                  ),
                ),
              ),
              const SizedBox(height: 16),
              Text(
                'Edit Profile',
                style: GoogleFonts.josefinSans(
                  fontSize: 18,
                  fontWeight: FontWeight.w600,
                  color: c.textPrimary,
                ),
              ),
              const SizedBox(height: 16),
              TextField(
                controller: _nameController,
                textCapitalization: TextCapitalization.words,
                style: GoogleFonts.josefinSans(color: c.textPrimary),
                decoration: _inputDecoration(
                  c,
                  'Display Name',
                  Icons.person_outline,
                ),
              ),
              const SizedBox(height: 12),
              TextField(
                controller: _bioController,
                maxLines: 3,
                minLines: 2,
                maxLength: 120,
                textCapitalization: TextCapitalization.sentences,
                style: GoogleFonts.josefinSans(color: c.textPrimary),
                decoration: _inputDecoration(
                  c,
                  'Bio',
                  Icons.info_outline_rounded,
                ),
              ),
              const SizedBox(height: 16),
              SizedBox(
                height: 48,
                child: ElevatedButton(
                  onPressed: () {
                    Navigator.pop(sheetContext);
                    _saveProfile();
                  },
                  style: ElevatedButton.styleFrom(
                    backgroundColor: c.buttonBg,
                    foregroundColor: c.buttonFg,
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(14),
                    ),
                  ),
                  child: Text(
                    'Save Changes',
                    style: GoogleFonts.josefinSans(
                      color: Colors.white,
                      fontSize: 15,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
              ),
            ],
          ),
        );
      },
    );
  }

  Future<void> _clearCache() async {
    final confirmed = await _confirmAction(
      title: 'Clear Local Cache',
      message:
          'This removes locally cached messages and contacts from this device. Your messages on the server stay safe and will re-sync.',
      confirmLabel: 'Clear Cache',
      isDestructive: true,
    );
    if (!confirmed) return;

    AppState.instance.clearUserSessionCache();
    final email = AuthService.instance.currentEmail;
    if (email != null) {
      final contacts = await chatApi.getUserContacts(email);
      AppState.instance.updateContacts(contacts);
      final chats = await chatApi.getAllChatsFormatted(email);
      AppState.instance.mergeAllChats(chats);
    }
    if (mounted) {
      setState(() {});
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Local cache cleared and synced')),
      );
    }
  }

  Future<void> _signOut() async {
    final confirmed = await _confirmAction(
      title: 'Sign Out',
      message: 'Are you sure you want to sign out of Aera?',
      confirmLabel: 'Sign Out',
      isDestructive: true,
    );
    if (!confirmed) return;

    await chatApi.setOffline();
    await AuthService.instance.signOut();
    AppState.instance.clearUserSessionCache();
    if (!mounted) return;
    Navigator.pushAndRemoveUntil(
      context,
      MaterialPageRoute(
        builder: (_) => LoginPage(toggleTheme: widget.toggleTheme),
      ),
      (_) => false,
    );
  }

  Future<bool> _confirmAction({
    required String title,
    required String message,
    required String confirmLabel,
    bool isDestructive = false,
  }) async {
    final c = AppThemeColors.of(context);
    final result = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: c.surface,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(18),
          side: BorderSide(color: c.border),
        ),
        title: Text(
          title,
          style: GoogleFonts.josefinSans(
            fontWeight: FontWeight.w600,
            color: c.textPrimary,
          ),
        ),
        content: Text(
          message,
          style: GoogleFonts.josefinSans(color: c.textSecondary, fontSize: 14),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx, false),
            child: Text(
              'Cancel',
              style: GoogleFonts.josefinSans(color: c.textSecondary),
            ),
          ),
          TextButton(
            onPressed: () => Navigator.pop(ctx, true),
            child: Text(
              confirmLabel,
              style: GoogleFonts.josefinSans(
                color: isDestructive
                    ? const Color(0xFFD96B6B)
                    : kPrimaryVariant,
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
    );
    return result == true;
  }

  String _bgLabel(String val) {
    if (val.isEmpty) return 'Default theme';
    if (val.startsWith('img:')) return 'Custom image';
    if (val.startsWith('asset:')) return 'Planet photo';
    return val.replaceFirst('preset:', '').replaceAll('_', ' ');
  }

  void _showChoiceSheet<T>({
    required String title,
    required List<({String label, String desc, T value})> options,
    required T currentValue,
    required ValueChanged<T> onSelected,
  }) {
    final c = AppThemeColors.of(context);
    final accent = c.isDark ? kPendingBubbleColor : kPrimaryVariant;

    showModalBottomSheet<void>(
      context: context,
      backgroundColor: c.surface,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(22)),
      ),
      builder: (ctx) => SafeArea(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            const SizedBox(height: 10),
            Container(
              width: 38,
              height: 4,
              decoration: BoxDecoration(
                color: c.border,
                borderRadius: BorderRadius.circular(2),
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(20, 14, 20, 6),
              child: Align(
                alignment: Alignment.centerLeft,
                child: Text(
                  title,
                  style: GoogleFonts.josefinSans(
                    fontSize: 18,
                    fontWeight: FontWeight.w600,
                    color: c.textPrimary,
                  ),
                ),
              ),
            ),
            ...options.map((opt) {
              final selected = opt.value == currentValue;
              return ListTile(
                contentPadding: const EdgeInsets.symmetric(horizontal: 20),
                title: Text(
                  opt.label,
                  style: GoogleFonts.josefinSans(
                    color: c.textPrimary,
                    fontWeight: selected ? FontWeight.w600 : FontWeight.w400,
                  ),
                ),
                subtitle: Text(
                  opt.desc,
                  style: GoogleFonts.exo2(
                    color: c.textSecondary,
                    fontSize: 12,
                  ),
                ),
                trailing: selected
                    ? Icon(Icons.check_rounded, color: accent)
                    : null,
                onTap: () {
                  HapticFeedback.selectionClick();
                  onSelected(opt.value);
                  Navigator.pop(ctx);
                },
              );
            }),
            const SizedBox(height: 12),
          ],
        ),
      ),
    );
  }

  void _pickImageQuality(int currentQuality) {
    final c = AppThemeColors.of(context);
    final accent = c.isDark ? kPendingBubbleColor : kPrimaryVariant;
    const options = [
      (label: 'Data Saver', desc: 'Fastest uploads • 25% quality', value: 25),
      (label: 'Balanced', desc: 'Recommended • 45% quality', value: 45),
      (label: 'High Quality', desc: 'Sharpest photos • 80% quality', value: 80),
    ];

    showModalBottomSheet<void>(
      context: context,
      backgroundColor: c.surface,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(22)),
      ),
      builder: (ctx) => SafeArea(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            const SizedBox(height: 10),
            Container(
              width: 38,
              height: 4,
              decoration: BoxDecoration(
                color: c.border,
                borderRadius: BorderRadius.circular(2),
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(20, 14, 20, 6),
              child: Align(
                alignment: Alignment.centerLeft,
                child: Text(
                  'Photo Upload Quality',
                  style: GoogleFonts.josefinSans(
                    fontSize: 18,
                    fontWeight: FontWeight.w700,
                    color: c.textPrimary,
                  ),
                ),
              ),
            ),
            for (final opt in options)
              ListTile(
                contentPadding:
                    const EdgeInsets.symmetric(horizontal: 20, vertical: 2),
                title: Text(
                  opt.label,
                  style: GoogleFonts.josefinSans(
                    fontSize: 15,
                    fontWeight: FontWeight.w600,
                    color: c.textPrimary,
                  ),
                ),
                subtitle: Text(
                  opt.desc,
                  style: GoogleFonts.josefinSans(
                    fontSize: 12.5,
                    color: c.textSecondary,
                  ),
                ),
                trailing: currentQuality == opt.value
                    ? Icon(Icons.check_circle_rounded, color: accent, size: 22)
                    : Icon(Icons.circle_outlined, color: c.border, size: 22),
                onTap: () {
                  HapticFeedback.selectionClick();
                  AppState.instance.setImageQuality(opt.value);
                  Navigator.pop(ctx);
                },
              ),
            const SizedBox(height: 12),
          ],
        ),
      ),
    );
  }

  void _showAboutDialog() {
    final c = AppThemeColors.of(context);
    showDialog<void>(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: c.surface,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(18),
          side: BorderSide(color: c.border),
        ),
        title: Text(
          'About Aera',
          style: GoogleFonts.josefinSans(
            fontWeight: FontWeight.w600,
            color: c.textPrimary,
          ),
        ),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'Version 1.0.0',
              style: GoogleFonts.spaceGrotesk(
                color: c.textSecondary,
                fontSize: 13,
              ),
            ),
            const SizedBox(height: 10),
            Text(
              'Aera Messenger — Across Space & Time.\n\nIncludes real-time 1-to-1 & group messaging, WebRTC voice calling, Live Type & Draw, Aurex AI with semantic vector search, Vanish Mode, scheduled messages, custom wallpapers, and offline-first caching.',
              style: GoogleFonts.exo2(
                color: c.textPrimary,
                fontSize: 13.5,
                height: 1.45,
              ),
            ),
            const SizedBox(height: 12),
            Text(
              'Made with ❤️ by Onkar',
              style: GoogleFonts.josefinSans(
                color: c.textSecondary,
                fontSize: 12,
              ),
            ),
          ],
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx),
            child: Text(
              'Close',
              style: GoogleFonts.josefinSans(
                color: c.textPrimary,
                fontWeight: FontWeight.w500,
              ),
            ),
          ),
        ],
      ),
    );
  }

  void _showMutedChatsSheet() {
    HapticFeedback.selectionClick();
    final c = AppThemeColors.of(context);
    showModalBottomSheet(
      context: context,
      backgroundColor: c.isDark ? kSurface : Colors.white,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(22)),
      ),
      builder: (ctx) => SafeArea(
        child: Padding(
          padding: const EdgeInsets.fromLTRB(20, 16, 20, 20),
          child: ValueListenableBuilder<Set<String>>(
            valueListenable: AppState.instance.mutedChatIds,
            builder: (_, muted, _) {
              final list = muted.toList();
              return Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Center(
                    child: Container(
                      width: 36,
                      height: 4,
                      decoration: BoxDecoration(
                        color: c.textSecondary.withValues(alpha: 0.3),
                        borderRadius: BorderRadius.circular(2),
                      ),
                    ),
                  ),
                  const SizedBox(height: 16),
                  Text(
                    'Muted Chats',
                    style: GoogleFonts.josefinSans(
                      fontSize: 18,
                      fontWeight: FontWeight.w600,
                      color: c.textPrimary,
                    ),
                  ),
                  const SizedBox(height: 4),
                  Text(
                    list.isEmpty
                        ? 'No muted conversations. Long-press any chat on Home to mute it.'
                        : '${list.length} muted conversation${list.length == 1 ? '' : 's'}',
                    style: GoogleFonts.josefinSans(
                      fontSize: 13,
                      color: c.textSecondary,
                    ),
                  ),
                  if (list.isNotEmpty) ...[
                    const SizedBox(height: 12),
                    ConstrainedBox(
                      constraints: const BoxConstraints(maxHeight: 280),
                      child: ListView.separated(
                        shrinkWrap: true,
                        itemCount: list.length,
                        separatorBuilder: (_, _) => const SizedBox(height: 6),
                        itemBuilder: (_, i) {
                          final chatId = list[i];
                          final contact =
                              AppState.instance.findContactByChatId(chatId);
                          final label = (contact?['name'] as String?)?.trim() ??
                              (contact?['group_name'] as String?)?.trim() ??
                              'Chat';
                          return ListTile(
                            contentPadding: EdgeInsets.zero,
                            leading: UserAvatar(
                              imageUrl: contact?['photo_url'] as String? ?? '',
                              size: 40,
                              borderRadius: 12,
                            ),
                            title: Text(
                              label,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: GoogleFonts.josefinSans(
                                fontSize: 15,
                                fontWeight: FontWeight.w600,
                                color: c.textPrimary,
                              ),
                            ),
                            trailing: TextButton(
                              onPressed: () {
                                HapticFeedback.lightImpact();
                                AppState.instance.toggleMuteChat(chatId);
                              },
                              child: const Text('Unmute'),
                            ),
                          );
                        },
                      ),
                    ),
                  ],
                ],
              );
            },
          ),
        ),
      ),
    );
  }

  void _showPrivacyTermsSheet() {
    HapticFeedback.selectionClick();
    final c = AppThemeColors.of(context);
    showModalBottomSheet(
      context: context,
      backgroundColor: c.isDark ? kSurface : Colors.white,
      isScrollControlled: true,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(22)),
      ),
      builder: (ctx) => SafeArea(
        child: Padding(
          padding: const EdgeInsets.fromLTRB(22, 16, 22, 24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Center(
                child: Container(
                  width: 36,
                  height: 4,
                  decoration: BoxDecoration(
                    color: c.textSecondary.withValues(alpha: 0.3),
                    borderRadius: BorderRadius.circular(2),
                  ),
                ),
              ),
              const SizedBox(height: 16),
              Text(
                'Privacy & Terms',
                style: GoogleFonts.josefinSans(
                  fontSize: 18,
                  fontWeight: FontWeight.w600,
                  color: c.textPrimary,
                ),
              ),
              const SizedBox(height: 10),
              Text(
                '• Your messages, media, and contacts are synced securely through your Aera account and cached locally on this device for offline access.\n\n'
                '• Presence, read receipts, and typing indicators respect the toggles you set in Privacy.\n\n'
                '• When you invoke @Aurex, only the prompt, conversation context, and any attached or replied images are sent to Aurex AI to generate a reply.',
                style: GoogleFonts.josefinSans(
                  fontSize: 13.5,
                  height: 1.45,
                  color: c.textSecondary,
                ),
              ),
              const SizedBox(height: 16),
              SizedBox(
                width: double.infinity,
                child: FilledButton(
                  onPressed: () => Navigator.pop(ctx),
                  style: FilledButton.styleFrom(
                    backgroundColor: kPrimaryVariant,
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(12),
                    ),
                  ),
                  child: const Text('Got it'),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final photoUrl = AuthService.instance.currentPhotoUrl;
    final email = AuthService.instance.currentEmail ?? '';
    final chatCount =
        (AppState.instance.allChats.value['chats'] as Map?)?.length ?? 0;
    final contactCount =
        (AppState.instance.contacts.value['contact_count'] as int?) ?? 0;
    final pendingSync = SyncQueueService.instance.pendingCount;

    return Scaffold(
      backgroundColor: c.background,
      appBar: AppBar(
        backgroundColor: c.appBar,
        foregroundColor: Colors.white,
        elevation: 0,
        scrolledUnderElevation: 0,
        bottom: appBarDivider(context),
        leading: IconButton(
          onPressed: () => Navigator.pop(context),
          icon: const Icon(Icons.arrow_back_ios_new_rounded, size: 20),
        ),
        title: Text(
          'Settings',
          style: GoogleFonts.josefinSans(
            fontSize: 18,
            fontWeight: FontWeight.w500,
          ),
        ),
        centerTitle: true,
      ),
      body: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 680),
          child: ListView(
            physics: const BouncingScrollPhysics(),
            padding: const EdgeInsets.fromLTRB(16, 22, 16, 32),
            children: [
          // Profile Header
          Column(
            children: [
              Stack(
                children: [
                  UserAvatar(
                    imageUrl: photoUrl,
                    size: 86,
                    borderRadius: 26,
                  ),
                  Positioned(
                    right: -2,
                    bottom: -2,
                    child: GestureDetector(
                      onTap: _isUploadingAvatar ? null : _changeAvatar,
                      child: Container(
                        padding: const EdgeInsets.all(6),
                        decoration: BoxDecoration(
                          color: kPrimaryVariant,
                          borderRadius: BorderRadius.circular(11),
                          border: Border.all(
                            color: c.isDark
                                ? kBackground
                                : const Color(0xFFF3F6FB),
                            width: 2,
                          ),
                        ),
                        child: _isUploadingAvatar
                            ? const SizedBox(
                                width: 13,
                                height: 13,
                                child: CircularProgressIndicator(
                                  strokeWidth: 1.6,
                                  color: Colors.white,
                                ),
                              )
                            : const Icon(
                                Icons.camera_alt_rounded,
                                size: 14,
                                color: Colors.white,
                              ),
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 14),
              Text(
                _displayName,
                textAlign: TextAlign.center,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: GoogleFonts.josefinSans(
                  fontSize: 21,
                  fontWeight: FontWeight.w600,
                  color: c.textPrimary,
                ),
              ),
              if (email.isNotEmpty) ...[
                const SizedBox(height: 3),
                Text(
                  email,
                  textAlign: TextAlign.center,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.spaceGrotesk(
                    fontSize: 12.5,
                    color: c.textSecondary,
                  ),
                ),
              ],
              const SizedBox(height: 8),
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 20),
                child: Text(
                  _bio.isNotEmpty ? _bio : 'No bio added yet',
                  textAlign: TextAlign.center,
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.josefinSans(
                    fontSize: 13.5,
                    color: _bio.isNotEmpty ? c.textSecondary : kTextHint,
                    fontStyle:
                        _bio.isNotEmpty ? FontStyle.normal : FontStyle.italic,
                  ),
                ),
              ),
              const SizedBox(height: 14),
              OutlinedButton.icon(
                onPressed: _openEditProfileSheet,
                icon: Icon(
                  Icons.edit_outlined,
                  size: 16,
                  color: c.textPrimary,
                ),
                label: Text(
                  'Edit Profile',
                  style: GoogleFonts.josefinSans(
                    color: c.textPrimary,
                    fontSize: 13.5,
                    fontWeight: FontWeight.w500,
                  ),
                ),
                style: OutlinedButton.styleFrom(
                  backgroundColor: c.surface,
                  side: BorderSide(color: c.border),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(20),
                  ),
                  padding: const EdgeInsets.symmetric(
                    horizontal: 18,
                    vertical: 8,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 26),
          _SettingsGroup(
            title: 'Appearance & Sound',
            children: [
              ValueListenableBuilder<bool>(
                valueListenable: AppState.instance.isDark,
                builder: (_, dark, _) => _SwitchSettingTile(
                  icon: Icons.dark_mode_outlined,
                  title: 'Dark Mode',
                  subtitle: 'Use cosmic dark theme',
                  value: dark,
                  onChanged: (val) => AppState.instance.setThemeDark(val),
                ),
              ),
              const _GroupDivider(),
              ValueListenableBuilder<bool>(
                valueListenable: AppState.instance.amoledMode,
                builder: (_, amoled, _) => _SwitchSettingTile(
                  icon: Icons.contrast_rounded,
                  title: 'AMOLED Pure Black',
                  subtitle: 'True #000000 pitch-black surfaces for OLED',
                  value: amoled,
                  onChanged: AppState.instance.setAmoledMode,
                ),
              ),
              const _GroupDivider(),
              ValueListenableBuilder<bool>(
                valueListenable: AppState.instance.soundEnabled,
                builder: (_, sound, _) => _SwitchSettingTile(
                  icon: Icons.volume_up_outlined,
                  title: 'Message Sounds',
                  subtitle: 'Play pop sound on send & receive',
                  value: sound,
                  onChanged: AppState.instance.setSoundEnabled,
                ),
              ),
              const _GroupDivider(),
              ValueListenableBuilder<bool>(
                valueListenable: AppState.instance.hapticsEnabled,
                builder: (_, haptics, _) => _SwitchSettingTile(
                  icon: Icons.vibration_rounded,
                  title: 'Haptic Feedback',
                  subtitle: 'Subtle vibration on taps and gestures',
                  value: haptics,
                  onChanged: AppState.instance.setHapticsEnabled,
                ),
              ),
              const _GroupDivider(),
              ValueListenableBuilder<bool>(
                valueListenable: AppState.instance.showHomeNotes,
                builder: (_, showNotes, _) => _SwitchSettingTile(
                  icon: Icons.sticky_note_2_outlined,
                  title: 'Notes Strip on Home',
                  subtitle: 'Show 24h notes & online dots above chats',
                  value: showNotes,
                  onChanged: AppState.instance.setShowHomeNotes,
                ),
              ),
              const _GroupDivider(),
              ValueListenableBuilder<bool>(
                valueListenable: AppState.instance.smartBubbleGrouping,
                builder: (_, grouped, _) => _SwitchSettingTile(
                  icon: Icons.layers_outlined,
                  title: 'Smart Bubble Grouping',
                  subtitle: 'Tighter spacing for consecutive messages',
                  value: grouped,
                  onChanged: AppState.instance.setSmartBubbleGrouping,
                ),
              ),
            ],
          ),
          const SizedBox(height: 18),
          _SettingsGroup(
            title: 'Wallpapers & Backgrounds',
            children: [
              ValueListenableBuilder<String>(
                valueListenable: AppState.instance.homeBackground,
                builder: (_, val, _) => _TapSettingTile(
                  icon: Icons.home_outlined,
                  title: 'Home Screen Background',
                  subtitle: _bgLabel(val),
                  onTap: () => showWallpaperPickerSheet(
                    context,
                    title: 'Home Screen Background',
                    currentValue: val,
                    onSelected: AppState.instance.setHomeBackground,
                  ),
                ),
              ),
              const _GroupDivider(),
              ValueListenableBuilder<Map<String, String>>(
                valueListenable: AppState.instance.chatBackgrounds,
                builder: (_, _, _) {
                  final val = AppState.instance.getDefaultChatBackground();
                  return _TapSettingTile(
                    icon: Icons.wallpaper_rounded,
                    title: 'Default Chat Background',
                    subtitle: _bgLabel(val),
                    onTap: () => showWallpaperPickerSheet(
                      context,
                      title: 'Default Chat Background',
                      currentValue: val,
                      onSelected: AppState.instance.setDefaultChatBackground,
                    ),
                  );
                },
              ),
              const _GroupDivider(),
              ValueListenableBuilder<String>(
                valueListenable: AppState.instance.liveBackground,
                builder: (_, val, _) => _TapSettingTile(
                  icon: Icons.draw_outlined,
                  title: 'Live Type & Draw Background',
                  subtitle: _bgLabel(val),
                  onTap: () => showWallpaperPickerSheet(
                    context,
                    title: 'Live Type & Draw Background',
                    currentValue: val,
                    onSelected: AppState.instance.setLiveBackground,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 18),
          _SettingsGroup(
            title: 'Chats & Media',
            children: [
              ValueListenableBuilder<bool>(
                valueListenable: AppState.instance.enterToSend,
                builder: (_, enterSend, _) => _SwitchSettingTile(
                  icon: Icons.keyboard_return_rounded,
                  title: 'Enter Key Sends',
                  subtitle: 'Send messages directly from keyboard',
                  value: enterSend,
                  onChanged: AppState.instance.setEnterToSend,
                ),
              ),
              const _GroupDivider(),
              ValueListenableBuilder<bool>(
                valueListenable: AppState.instance.autoDownloadMedia,
                builder: (_, autoDl, _) => _SwitchSettingTile(
                  icon: Icons.photo_library_outlined,
                  title: 'Auto-Download Media',
                  subtitle: 'Load shared photos automatically in chats',
                  value: autoDl,
                  onChanged: AppState.instance.setAutoDownloadMedia,
                ),
              ),
              const _GroupDivider(),
              ValueListenableBuilder<bool>(
                valueListenable: AppState.instance.swipeToReplyEnabled,
                builder: (_, swipeReply, _) => _SwitchSettingTile(
                  icon: Icons.reply_rounded,
                  title: 'Swipe to Reply',
                  subtitle: 'Swipe right on any message to quote it',
                  value: swipeReply,
                  onChanged: AppState.instance.setSwipeToReplyEnabled,
                ),
              ),
              const _GroupDivider(),
              ValueListenableBuilder<int>(
                valueListenable: AppState.instance.imageQuality,
                builder: (_, quality, _) {
                  final label = quality >= 70
                      ? 'High ($quality%)'
                      : (quality >= 40
                          ? 'Balanced ($quality%)'
                          : 'Data Saver ($quality%)');
                  return _TapSettingTile(
                    icon: Icons.high_quality_outlined,
                    title: 'Photo Upload Quality',
                    subtitle: label,
                    onTap: () => _pickImageQuality(quality),
                  );
                },
              ),
            ],
          ),
          const SizedBox(height: 18),
          _SettingsGroup(
            title: 'Aurex AI & Context',
            children: [
              ValueListenableBuilder<bool>(
                valueListenable: AppState.instance.aiContextEnabled,
                builder: (_, enabled, _) => _SwitchSettingTile(
                  icon: Icons.psychology_outlined,
                  title: 'Conversation Memory',
                  subtitle: 'Use summarized past messages & vector context',
                  value: enabled,
                  onChanged: AppState.instance.setAiContextEnabled,
                ),
              ),
              const _GroupDivider(),
              ValueListenableBuilder<int>(
                valueListenable: AppState.instance.aiContextDepth,
                builder: (_, depth, _) {
                  final desc = depth <= 4
                      ? 'Compact • last $depth messages'
                      : (depth <= 8
                          ? 'Balanced • last $depth messages'
                          : 'Deep • last $depth messages');
                  return _TapSettingTile(
                    icon: Icons.short_text_rounded,
                    title: 'Context Window',
                    subtitle: desc,
                    onTap: () => _showChoiceSheet<int>(
                      title: 'AI Context Window',
                      currentValue: depth,
                      options: const [
                        (
                          label: 'Compact (4 messages)',
                          desc: 'Faster replies, lowest token usage',
                          value: 4,
                        ),
                        (
                          label: 'Balanced (8 messages)',
                          desc: 'Recommended for everyday chats',
                          value: 8,
                        ),
                        (
                          label: 'Deep (14 messages)',
                          desc: 'Remembers longer conversation threads',
                          value: 14,
                        ),
                      ],
                      onSelected: AppState.instance.setAiContextDepth,
                    ),
                  );
                },
              ),
              const _GroupDivider(),
              ValueListenableBuilder<bool>(
                valueListenable: AppState.instance.aiAutoReplyImages,
                builder: (_, enabled, _) => _SwitchSettingTile(
                  icon: Icons.image_search_rounded,
                  title: 'Image Understanding',
                  subtitle: 'Allow Aurex to analyze attached & replied photos',
                  value: enabled,
                  onChanged: AppState.instance.setAiAutoReplyImages,
                ),
              ),
            ],
          ),
          const SizedBox(height: 18),
          _SettingsGroup(
            title: 'Semantic Search',
            children: [
              ValueListenableBuilder<bool>(
                valueListenable: AppState.instance.semanticSearchEnabled,
                builder: (_, enabled, _) => _SwitchSettingTile(
                  icon: Icons.manage_search_rounded,
                  title: 'Search by Meaning',
                  subtitle: 'Use vector embeddings to find similar messages',
                  value: enabled,
                  onChanged: AppState.instance.setSemanticSearchEnabled,
                ),
              ),
              const _GroupDivider(),
              ValueListenableBuilder<int>(
                valueListenable: AppState.instance.semanticSearchLimit,
                builder: (_, limit, _) => _TapSettingTile(
                  icon: Icons.format_list_numbered_rounded,
                  title: 'Max Search Results',
                  subtitle: 'Return up to $limit matches per query',
                  onTap: () => _showChoiceSheet<int>(
                    title: 'Semantic Search Results',
                    currentValue: limit,
                    options: const [
                      (
                        label: 'Focused (8 results)',
                        desc: 'Only the closest semantic matches',
                        value: 8,
                      ),
                      (
                        label: 'Standard (12 results)',
                        desc: 'Recommended balance of accuracy & reach',
                        value: 12,
                      ),
                      (
                        label: 'Broad (20 results)',
                        desc: 'Search deeper across chat history',
                        value: 20,
                      ),
                    ],
                    onSelected: AppState.instance.setSemanticSearchLimit,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 18),
          _SettingsGroup(
            title: 'Voice Calling',
            children: [
              if (!kIsWeb) ...[
                ValueListenableBuilder<bool>(
                  valueListenable: AppState.instance.defaultSpeakerOn,
                  builder: (_, speaker, _) => _SwitchSettingTile(
                    icon: Icons.volume_up_outlined,
                    title: 'Start on Speakerphone',
                    subtitle: 'Route call audio to speaker automatically',
                    value: speaker,
                    onChanged: AppState.instance.setDefaultSpeakerOn,
                  ),
                ),
                const _GroupDivider(),
              ],
              ValueListenableBuilder<String>(
                valueListenable: AppState.instance.callQualityMode,
                builder: (_, mode, _) {
                  final label = switch (mode) {
                    'low_data' => 'Low Data (16 kHz mono)',
                    'hd' => 'HD Voice (48 kHz)',
                    _ => 'Balanced (Recommended)',
                  };
                  return _TapSettingTile(
                    icon: Icons.graphic_eq_rounded,
                    title: 'Call Audio Quality',
                    subtitle: label,
                    onTap: () => _showChoiceSheet<String>(
                      title: 'Call Audio Quality',
                      currentValue: mode,
                      options: const [
                        (
                          label: 'Low Data',
                          desc: '16 kHz • Best for weak mobile networks',
                          value: 'low_data',
                        ),
                        (
                          label: 'Balanced',
                          desc: 'Recommended clarity & stability',
                          value: 'balanced',
                        ),
                        (
                          label: 'HD Voice',
                          desc: '48 kHz • Highest clarity on Wi-Fi/5G',
                          value: 'hd',
                        ),
                      ],
                      onSelected: AppState.instance.setCallQualityMode,
                    ),
                  );
                },
              ),
              const _GroupDivider(),
              ValueListenableBuilder<int>(
                valueListenable: AppState.instance.ringTimeoutSeconds,
                builder: (_, secs, _) => _TapSettingTile(
                  icon: Icons.timer_outlined,
                  title: 'Ring Timeout',
                  subtitle: 'Stop ringing after $secs seconds',
                  onTap: () => _showChoiceSheet<int>(
                    title: 'Ring Timeout',
                    currentValue: secs,
                    options: const [
                      (
                        label: '30 seconds',
                        desc: 'Short ring before hanging up',
                        value: 30,
                      ),
                      (
                        label: '45 seconds',
                        desc: 'Standard ring duration',
                        value: 45,
                      ),
                      (
                        label: '60 seconds',
                        desc: 'Extended ring duration',
                        value: 60,
                      ),
                    ],
                    onSelected: AppState.instance.setRingTimeoutSeconds,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 18),
          _SettingsGroup(
            title: 'Privacy',
            children: [
              ValueListenableBuilder<bool>(
                valueListenable: AppState.instance.onlineStatusEnabled,
                builder: (_, online, _) => _SwitchSettingTile(
                  icon: Icons.circle_outlined,
                  title: 'Online Status',
                  subtitle: 'Show when you are active',
                  value: online,
                  onChanged: (val) {
                    AppState.instance.setOnlineStatusEnabled(val);
                    if (val) {
                      chatApi.setOnline();
                    } else {
                      chatApi.setOffline();
                    }
                  },
                ),
              ),
              const _GroupDivider(),
              ValueListenableBuilder<bool>(
                valueListenable: AppState.instance.readReceiptsEnabled,
                builder: (_, receipts, _) => _SwitchSettingTile(
                  icon: Icons.done_all_rounded,
                  title: 'Read Receipts',
                  subtitle: 'Let others see when you read messages',
                  value: receipts,
                  onChanged: AppState.instance.setReadReceiptsEnabled,
                ),
              ),
              const _GroupDivider(),
              ValueListenableBuilder<bool>(
                valueListenable: AppState.instance.typingIndicatorsEnabled,
                builder: (_, typing, _) => _SwitchSettingTile(
                  icon: Icons.more_horiz_rounded,
                  title: 'Typing Indicators',
                  subtitle: 'Show when you are typing',
                  value: typing,
                  onChanged: AppState.instance.setTypingIndicatorsEnabled,
                ),
              ),
              const _GroupDivider(),
              ValueListenableBuilder<Set<String>>(
                valueListenable: AppState.instance.mutedChatIds,
                builder: (_, muted, _) => _TapSettingTile(
                  icon: Icons.notifications_off_outlined,
                  title: 'Muted Chats',
                  subtitle: muted.isEmpty
                      ? 'No muted conversations'
                      : '${muted.length} muted conversation${muted.length == 1 ? '' : 's'}',
                  onTap: _showMutedChatsSheet,
                ),
              ),
            ],
          ),
          const SizedBox(height: 18),
          _SettingsGroup(
            title: 'Notifications & Sync',
            children: [
              ValueListenableBuilder<bool>(
                valueListenable: AppState.instance.inAppNotifications,
                builder: (_, inApp, _) => _SwitchSettingTile(
                  icon: Icons.notifications_active_outlined,
                  title: 'In-App Alerts',
                  subtitle: 'Show incoming message banners while active',
                  value: inApp,
                  onChanged: AppState.instance.setInAppNotifications,
                ),
              ),
              const _GroupDivider(),
              ValueListenableBuilder<bool>(
                valueListenable: AppState.instance.notificationPreviewsEnabled,
                builder: (_, previews, _) => _SwitchSettingTile(
                  icon: Icons.visibility_outlined,
                  title: 'Message Previews',
                  subtitle: 'Show message text inside notifications',
                  value: previews,
                  onChanged: AppState.instance.setNotificationPreviewsEnabled,
                ),
              ),
              const _GroupDivider(),
              _TapSettingTile(
                icon: Icons.tune_rounded,
                title: 'System Notifications',
                subtitle: kIsWeb
                    ? 'Manage notifications in your browser settings'
                    : 'Manage OS push notification permissions',
                onTap: () {
                  if (kIsWeb) {
                    ScaffoldMessenger.of(context).showSnackBar(
                      const SnackBar(
                        content: Text(
                          'Manage site notifications from your browser address bar.',
                        ),
                      ),
                    );
                    return;
                  }
                  openAppSettings();
                },
              ),
              if (!kIsWeb) ...[
                const _GroupDivider(),
                _TapSettingTile(
                  icon: Icons.battery_saver_rounded,
                  title: 'Background Calls & Battery',
                  subtitle: 'Allow unrestricted background calls & popups',
                  onTap: () async {
                    HapticFeedback.selectionClick();
                    final status =
                        await Permission.ignoreBatteryOptimizations.request();
                    if (!status.isGranted && mounted) {
                      openAppSettings();
                    }
                  },
                ),
              ],
              const _GroupDivider(),
              _TapSettingTile(
                icon: Icons.sync_rounded,
                title: 'Sync Messages Now',
                subtitle: _isSyncing
                    ? 'Syncing...'
                    : (pendingSync > 0
                        ? '$pendingSync queued item${pendingSync == 1 ? '' : 's'} waiting'
                        : 'All messages synced'),
                onTap: _syncNow,
              ),
              const _GroupDivider(),
              _TapSettingTile(
                icon: Icons.cleaning_services_outlined,
                title: 'Clear Local Cache',
                subtitle: '$chatCount chats • $contactCount contacts cached',
                onTap: _clearCache,
              ),
            ],
          ),
          const SizedBox(height: 18),
          _SettingsGroup(
            title: 'Tools & Quick Actions',
            children: [
              ValueListenableBuilder<List<Map<String, dynamic>>>(
                valueListenable: ScheduledMessageService.instance.items,
                builder: (_, scheduled, _) => _TapSettingTile(
                  icon: Icons.schedule_send_rounded,
                  title: 'Scheduled Messages',
                  subtitle: scheduled.isEmpty
                      ? 'No queued messages'
                      : '${scheduled.length} waiting • Tap to clear all',
                  onTap: scheduled.isEmpty
                      ? () {
                          ScaffoldMessenger.of(context).showSnackBar(
                            const SnackBar(
                              content: Text(
                                'Long-press Send in any chat to schedule a message.',
                              ),
                              duration: Duration(seconds: 2),
                            ),
                          );
                        }
                      : () {
                          HapticFeedback.selectionClick();
                          for (final item in List.of(scheduled)) {
                            ScheduledMessageService.instance.cancelScheduled(
                              item['id']?.toString() ?? '',
                            );
                          }
                          ScaffoldMessenger.of(context).showSnackBar(
                            const SnackBar(
                              content: Text('Cleared all scheduled messages'),
                              duration: Duration(seconds: 1),
                            ),
                          );
                        },
                ),
              ),
              const _GroupDivider(),
              ValueListenableBuilder<Map<String, int>>(
                valueListenable: AppState.instance.vanishTimers,
                builder: (_, timers, _) => _TapSettingTile(
                  icon: Icons.timer_outlined,
                  title: 'Active Vanish Chats',
                  subtitle: timers.isEmpty
                      ? 'No active disappearing timers'
                      : '${timers.length} chat${timers.length == 1 ? '' : 's'} • Tap to turn all off',
                  onTap: timers.isEmpty
                      ? () {
                          ScaffoldMessenger.of(context).showSnackBar(
                            const SnackBar(
                              content: Text(
                                'Enable Vanish Mode from the ⋮ menu in any chat.',
                              ),
                              duration: Duration(seconds: 2),
                            ),
                          );
                        }
                      : () {
                          HapticFeedback.selectionClick();
                          for (final cid in timers.keys.toList()) {
                            AppState.instance.setVanishSeconds(cid, 0);
                          }
                          ScaffoldMessenger.of(context).showSnackBar(
                            const SnackBar(
                              content: Text('Vanish Mode turned off everywhere'),
                              duration: Duration(seconds: 1),
                            ),
                          );
                        },
                ),
              ),
              const _GroupDivider(),
              _TapSettingTile(
                icon: Icons.format_color_reset_outlined,
                title: 'Reset All Wallpapers',
                subtitle: 'Restore default theme on Home, Chats & Live',
                onTap: () {
                  HapticFeedback.selectionClick();
                  AppState.instance.setHomeBackground('');
                  AppState.instance.setLiveBackground('');
                  for (final cid
                      in AppState.instance.chatBackgrounds.value.keys.toList()) {
                    AppState.instance.setChatBackground(cid, '');
                  }
                  ScaffoldMessenger.of(context).showSnackBar(
                    const SnackBar(
                      content: Text('All wallpapers reset to default'),
                      duration: Duration(seconds: 1),
                    ),
                  );
                },
              ),
            ],
          ),
          const SizedBox(height: 18),
          _CreatorCard(
            onCopyLink: (label, url) async {
              HapticFeedback.lightImpact();
              final messenger = ScaffoldMessenger.of(context);
              await Clipboard.setData(ClipboardData(text: url));
              if (!mounted) return;
              messenger.showSnackBar(
                SnackBar(
                  content: Text('$label copied: $url'),
                  duration: const Duration(seconds: 2),
                ),
              );
            },
          ),
          const SizedBox(height: 18),
          _SettingsGroup(
            title: 'Account & Info',
            children: [
              _TapSettingTile(
                icon: Icons.shield_outlined,
                title: 'Privacy & Terms',
                subtitle: 'Data handling and Aurex AI usage',
                onTap: _showPrivacyTermsSheet,
              ),
              const _GroupDivider(),
              _TapSettingTile(
                icon: Icons.info_outline_rounded,
                title: 'About Aera',
                subtitle: 'Version 1.0.0',
                onTap: _showAboutDialog,
              ),
              const _GroupDivider(),
              _TapSettingTile(
                icon: Icons.logout_rounded,
                title: 'Sign Out',
                subtitle: 'Log out of your account on this device',
                iconColor: const Color(0xFFD96B6B),
                textColor: const Color(0xFFD96B6B),
                onTap: _signOut,
              ),
            ],
          ),
        ],
      ),
      ),
      ),
    );
  }

  InputDecoration _inputDecoration(
    AppThemeColors c,
    String label,
    IconData icon,
  ) {
    return InputDecoration(
      labelText: label,
      labelStyle: GoogleFonts.josefinSans(color: c.textSecondary, fontSize: 13),
      prefixIcon: Icon(icon, color: c.textSecondary, size: 20),
      filled: true,
      fillColor: c.inputBg,
      enabledBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(14),
        borderSide: BorderSide(color: c.border),
      ),
      focusedBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(14),
        borderSide: const BorderSide(color: kPrimaryVariant, width: 1.4),
      ),
    );
  }
}

class _CreatorCard extends StatelessWidget {
  final Future<void> Function(String label, String url) onCopyLink;

  const _CreatorCard({required this.onCopyLink});

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final accent = c.isDark ? kPendingBubbleColor : kPrimaryVariant;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Padding(
          padding: const EdgeInsets.only(left: 10, bottom: 8),
          child: Text(
            'Creator & Developer',
            style: GoogleFonts.josefinSans(
              fontSize: 13,
              fontWeight: FontWeight.w600,
              color: c.isDark ? c.textSecondary : kPrimaryVariant,
            ),
          ),
        ),
        Container(
          padding: const EdgeInsets.all(16),
          decoration: BoxDecoration(
            color: c.surface,
            borderRadius: BorderRadius.circular(16),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Container(
                    width: 56,
                    height: 56,
                    padding: const EdgeInsets.all(2),
                    decoration: BoxDecoration(
                      borderRadius: BorderRadius.circular(16),
                      border: Border.all(color: kPrimaryVariant, width: 1.6),
                    ),
                    child: ClipRRect(
                      borderRadius: BorderRadius.circular(14),
                      child: Image.asset(
                        'assets/images/Onkar_Proff.png',
                        fit: BoxFit.cover,
                        errorBuilder: (_, __, ___) => Icon(
                          Icons.person_rounded,
                          color: c.textSecondary,
                          size: 28,
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          children: [
                            Flexible(
                              child: Text(
                                'Onkar Gaikwad',
                                overflow: TextOverflow.ellipsis,
                                style: GoogleFonts.josefinSans(
                                  fontSize: 16,
                                  fontWeight: FontWeight.w600,
                                  color: c.textPrimary,
                                ),
                              ),
                            ),
                            const SizedBox(width: 6),
                            Container(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 6,
                                vertical: 2,
                              ),
                              decoration: BoxDecoration(
                                color: accent.withValues(alpha: 0.15),
                                borderRadius: BorderRadius.circular(6),
                              ),
                              child: Text(
                                'IIT Gandhinagar',
                                style: GoogleFonts.spaceGrotesk(
                                  fontSize: 9.5,
                                  fontWeight: FontWeight.w600,
                                  color: accent,
                                ),
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 2),
                        Text(
                          'Developer · AI Student',
                          style: GoogleFonts.josefinSans(
                            fontSize: 12.5,
                            color: c.textSecondary,
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 12),
              Text(
                "Hey! I'm Onkar 👋 AI student at IIT Gandhinagar who loves building apps, experimenting with AI, and turning random ideas into actual projects.",
                style: GoogleFonts.josefinSans(
                  fontSize: 13,
                  height: 1.45,
                  color: c.textSecondary,
                ),
              ),
              const SizedBox(height: 14),
              InkWell(
                onTap: () {
                  Navigator.push(
                    context,
                    MaterialPageRoute(
                      builder: (_) => const AboutDeveloperPage(),
                    ),
                  );
                },
                borderRadius: BorderRadius.circular(12),
                child: Container(
                  width: double.infinity,
                  padding: const EdgeInsets.symmetric(
                    vertical: 10,
                    horizontal: 12,
                  ),
                  decoration: BoxDecoration(
                    color: kPrimaryVariant.withValues(alpha: 0.14),
                    borderRadius: BorderRadius.circular(12),
                    border: Border.all(
                      color: kPrimaryVariant.withValues(alpha: 0.35),
                    ),
                  ),
                  child: Row(
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      Icon(Icons.badge_outlined, size: 16, color: accent),
                      const SizedBox(width: 6),
                      Text(
                        'About Developer & Full Story',
                        style: GoogleFonts.josefinSans(
                          fontSize: 13,
                          fontWeight: FontWeight.w600,
                          color: accent,
                        ),
                      ),
                      const SizedBox(width: 4),
                      Icon(
                        Icons.arrow_forward_rounded,
                        size: 14,
                        color: accent,
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 10),
              Row(
                children: [
                  Expanded(
                    child: _CreatorMiniLink(
                      icon: Icons.code_rounded,
                      label: 'GitHub',
                      onTap: () => onCopyLink(
                        'GitHub',
                        'https://github.com/OnkarGaikwad-astro',
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: _CreatorMiniLink(
                      icon: Icons.language_rounded,
                      label: 'Portfolio',
                      onTap: () => onCopyLink(
                        'Portfolio',
                        'https://astronkar.in',
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: _CreatorMiniLink(
                      icon: Icons.work_outline_rounded,
                      label: 'LinkedIn',
                      onTap: () => onCopyLink(
                        'LinkedIn',
                        'https://www.linkedin.com/in/onk4r/',
                      ),
                    ),
                  ),
                ],
              ),
            ],
          ),
        ),
      ],
    );
  }
}

class _CreatorMiniLink extends StatelessWidget {
  final IconData icon;
  final String label;
  final VoidCallback onTap;

  const _CreatorMiniLink({
    required this.icon,
    required this.label,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    return Material(
      color: c.inputBg,
      borderRadius: BorderRadius.circular(11),
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: onTap,
        child: Container(
          padding: const EdgeInsets.symmetric(vertical: 9),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(11),
            border: Border.all(color: c.border),
          ),
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              Icon(icon, size: 15, color: c.textPrimary),
              const SizedBox(width: 5),
              Text(
                label,
                style: GoogleFonts.josefinSans(
                  fontSize: 12,
                  fontWeight: FontWeight.w500,
                  color: c.textPrimary,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _SettingsGroup extends StatelessWidget {
  final String title;
  final List<Widget> children;

  const _SettingsGroup({required this.title, required this.children});

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Padding(
          padding: const EdgeInsets.only(left: 10, bottom: 8),
          child: Text(
            title,
            style: GoogleFonts.josefinSans(
              fontSize: 13,
              fontWeight: FontWeight.w600,
              color: c.isDark ? c.textSecondary : kPrimaryVariant,
            ),
          ),
        ),
        Material(
          color: c.surface,
          borderRadius: BorderRadius.circular(16),
          clipBehavior: Clip.antiAlias,
          child: Column(children: children),
        ),
      ],
    );
  }
}

class _GroupDivider extends StatelessWidget {
  const _GroupDivider();

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    return Divider(
      height: 1,
      thickness: 0.7,
      indent: 54,
      color: c.divider,
    );
  }
}

class _SwitchSettingTile extends StatelessWidget {
  final IconData icon;
  final String title;
  final String subtitle;
  final bool value;
  final ValueChanged<bool> onChanged;

  const _SwitchSettingTile({
    required this.icon,
    required this.title,
    required this.subtitle,
    required this.value,
    required this.onChanged,
  });

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    return SwitchListTile(
      contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 2),
      secondary: Icon(icon, size: 21, color: c.textSecondary),
      title: Text(
        title,
        style: GoogleFonts.josefinSans(
          fontSize: 14.5,
          fontWeight: FontWeight.w500,
          color: c.textPrimary,
        ),
      ),
      subtitle: Text(
        subtitle,
        style: GoogleFonts.josefinSans(fontSize: 12, color: c.textSecondary),
      ),
      value: value,
      activeThumbColor: c.buttonFg,
      activeTrackColor: c.buttonBg,
      onChanged: onChanged,
    );
  }
}

class _TapSettingTile extends StatelessWidget {
  final IconData icon;
  final String title;
  final String subtitle;
  final Color? iconColor;
  final Color? textColor;
  final VoidCallback onTap;

  const _TapSettingTile({
    required this.icon,
    required this.title,
    required this.subtitle,
    required this.onTap,
    this.iconColor,
    this.textColor,
  });

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    return ListTile(
      contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 2),
      onTap: onTap,
      leading: Icon(icon, size: 21, color: iconColor ?? c.textSecondary),
      title: Text(
        title,
        style: GoogleFonts.josefinSans(
          fontSize: 14.5,
          fontWeight: FontWeight.w500,
          color: textColor ?? c.textPrimary,
        ),
      ),
      subtitle: Text(
        subtitle,
        style: GoogleFonts.josefinSans(fontSize: 12, color: c.textSecondary),
      ),
      trailing: Icon(
        Icons.chevron_right_rounded,
        color: c.textSecondary,
        size: 20,
      ),
    );
  }
}
