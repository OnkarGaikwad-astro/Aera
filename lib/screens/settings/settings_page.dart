import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/media_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/services/sync_queue_service.dart';
import 'package:aera/screens/auth/login_page.dart';
import 'package:aera/widgets/user_avatar.dart';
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

  @override
  void initState() {
    super.initState();
    _nameController.text = AuthService.instance.currentDisplayName;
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
    setState(() {
      _bioController.text = userRow?['bio']?.toString() ?? '';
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

    FocusScope.of(context).unfocus();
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
                color: isDestructive ? const Color(0xFFD96B6B) : kAccent,
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
    );
    return result == true;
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
              'Aera Messenger — fast real-time messaging, groups, media sharing, and Aurex AI assistant.',
              style: GoogleFonts.josefinSans(
                color: c.textPrimary,
                fontSize: 14,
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
              style: GoogleFonts.josefinSans(color: kAccent),
            ),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final photoUrl = AuthService.instance.currentPhotoUrl;
    final email = AuthService.instance.currentEmail ?? '';

    return Scaffold(
      appBar: AppBar(
        backgroundColor: c.appBar,
        leading: IconButton(
          onPressed: () => Navigator.pop(context),
          icon: const Icon(Icons.arrow_back_ios_new_rounded),
        ),
        title: Text(
          'Settings',
          style: GoogleFonts.josefinSans(
            letterSpacing: 2,
            fontWeight: FontWeight.w500,
          ),
        ),
        centerTitle: true,
      ),
      body: ListView(
        padding: const EdgeInsets.all(14),
        children: [
          _SectionCard(
            title: 'Profile',
            children: [
              Padding(
                padding: const EdgeInsets.all(12),
                child: Column(
                  children: [
                    Row(
                      children: [
                        Stack(
                          children: [
                            UserAvatar(
                              imageUrl: photoUrl,
                              size: 64,
                              borderRadius: 16,
                            ),
                            Positioned(
                              right: -2,
                              bottom: -2,
                              child: GestureDetector(
                                onTap: _isUploadingAvatar ? null : _changeAvatar,
                                child: Container(
                                  padding: const EdgeInsets.all(5),
                                  decoration: BoxDecoration(
                                    color: kPrimaryVariant,
                                    borderRadius: BorderRadius.circular(10),
                                    border: Border.all(
                                      color: c.surface,
                                      width: 1.5,
                                    ),
                                  ),
                                  child: _isUploadingAvatar
                                      ? const SizedBox(
                                          width: 12,
                                          height: 12,
                                          child: CircularProgressIndicator(
                                            strokeWidth: 1.5,
                                            color: Colors.white,
                                          ),
                                        )
                                      : const Icon(
                                          Icons.camera_alt_rounded,
                                          size: 13,
                                          color: Colors.white,
                                        ),
                                ),
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(width: 14),
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                AuthService.instance.currentDisplayName,
                                overflow: TextOverflow.ellipsis,
                                style: GoogleFonts.josefinSans(
                                  fontSize: 16,
                                  fontWeight: FontWeight.w600,
                                  color: c.textPrimary,
                                ),
                              ),
                              const SizedBox(height: 3),
                              Text(
                                email,
                                overflow: TextOverflow.ellipsis,
                                style: GoogleFonts.spaceGrotesk(
                                  fontSize: 12,
                                  color: c.textSecondary,
                                ),
                              ),
                            ],
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 14),
                    TextField(
                      controller: _nameController,
                      style: GoogleFonts.josefinSans(color: c.textPrimary),
                      decoration: _inputDecoration(
                        c,
                        'Display Name',
                        Icons.person_outline,
                      ),
                    ),
                    const SizedBox(height: 10),
                    TextField(
                      controller: _bioController,
                      maxLines: 2,
                      style: GoogleFonts.josefinSans(color: c.textPrimary),
                      decoration: _inputDecoration(
                        c,
                        'Bio',
                        Icons.info_outline_rounded,
                      ),
                    ),
                    const SizedBox(height: 12),
                    SizedBox(
                      width: double.infinity,
                      child: ElevatedButton(
                        onPressed: _saveProfile,
                        style: ElevatedButton.styleFrom(
                          backgroundColor: kPrimaryVariant,
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(12),
                          ),
                          padding: const EdgeInsets.symmetric(vertical: 11),
                        ),
                        child: Text(
                          'Save Profile',
                          style: GoogleFonts.josefinSans(
                            color: Colors.white,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
          const SizedBox(height: 14),
          _SectionCard(
            title: 'Appearance & Audio',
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
              Divider(height: 1, thickness: 0.8, color: c.divider),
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
            ],
          ),
          const SizedBox(height: 14),
          _SectionCard(
            title: 'Privacy & Messaging',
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
              Divider(height: 1, thickness: 0.8, color: c.divider),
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
              Divider(height: 1, thickness: 0.8, color: c.divider),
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
            ],
          ),
          const SizedBox(height: 14),
          _SectionCard(
            title: 'Notifications & Storage',
            children: [
              _TapSettingTile(
                icon: Icons.notifications_none_rounded,
                title: 'System Notification Settings',
                subtitle: 'Manage OS push notification permissions',
                onTap: () => openAppSettings(),
              ),
              Divider(height: 1, thickness: 0.8, color: c.divider),
              _TapSettingTile(
                icon: Icons.cleaning_services_outlined,
                title: 'Clear Local Cache',
                subtitle: 'Free local storage and re-sync from server',
                onTap: _clearCache,
              ),
            ],
          ),
          const SizedBox(height: 14),
          _SectionCard(
            title: 'About & Account',
            children: [
              _TapSettingTile(
                icon: Icons.info_outline_rounded,
                title: 'About Aera',
                subtitle: 'Version 1.0.0',
                onTap: _showAboutDialog,
              ),
              Divider(height: 1, thickness: 0.8, color: c.divider),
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
          const SizedBox(height: 24),
        ],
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
        borderRadius: BorderRadius.circular(12),
        borderSide: BorderSide(color: c.border),
      ),
      focusedBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(12),
        borderSide: const BorderSide(color: kPrimaryVariant),
      ),
    );
  }
}

class _SectionCard extends StatelessWidget {
  final String title;
  final List<Widget> children;

  const _SectionCard({required this.title, required this.children});

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Padding(
          padding: const EdgeInsets.only(left: 6, bottom: 6),
          child: Text(
            title.toUpperCase(),
            style: GoogleFonts.spaceGrotesk(
              fontSize: 11,
              letterSpacing: 1.4,
              fontWeight: FontWeight.w600,
              color: c.textSecondary,
            ),
          ),
        ),
        Container(
          decoration: BoxDecoration(
            color: c.surface,
            borderRadius: BorderRadius.circular(16),
            border: Border.all(color: c.border),
          ),
          child: Column(children: children),
        ),
      ],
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
      secondary: Container(
        padding: const EdgeInsets.all(7),
        decoration: BoxDecoration(
          color: c.inputBg,
          borderRadius: BorderRadius.circular(9),
        ),
        child: Icon(icon, size: 19, color: c.textPrimary),
      ),
      title: Text(
        title,
        style: GoogleFonts.josefinSans(
          fontSize: 14,
          fontWeight: FontWeight.w600,
          color: c.textPrimary,
        ),
      ),
      subtitle: Text(
        subtitle,
        style: GoogleFonts.josefinSans(fontSize: 12, color: c.textSecondary),
      ),
      value: value,
      activeTrackColor: kPrimaryVariant,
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
      onTap: onTap,
      leading: Container(
        padding: const EdgeInsets.all(7),
        decoration: BoxDecoration(
          color: c.inputBg,
          borderRadius: BorderRadius.circular(9),
        ),
        child: Icon(icon, size: 19, color: iconColor ?? c.textPrimary),
      ),
      title: Text(
        title,
        style: GoogleFonts.josefinSans(
          fontSize: 14,
          fontWeight: FontWeight.w600,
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
