import 'dart:async';

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/screens/contacts/create_group_page.dart';
import 'package:aera/widgets/loading_dialog.dart';
import 'package:aera/widgets/people_skeleton_list.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

class AddContactPage extends StatefulWidget {
  const AddContactPage({super.key});

  @override
  State<AddContactPage> createState() => _AddContactPageState();
}

class _AddContactPageState extends State<AddContactPage> {
  final TextEditingController _searchController = TextEditingController();
  Map<String, dynamic> _result = {'count': null, 'users': <dynamic>[]};
  Timer? _searchDebounce;

  @override
  void initState() {
    super.initState();
    _fetchAllUsers();
  }

  @override
  void dispose() {
    _searchDebounce?.cancel();
    _searchController.dispose();
    super.dispose();
  }

  List<dynamic> _filterOutSelf(List<dynamic> users) {
    final myEmail = AuthService.instance.currentEmail;
    if (myEmail == null) return users;
    return users
        .where((u) => u is Map && u['user_id']?.toString() != myEmail)
        .toList();
  }

  Future<void> _fetchAllUsers() async {
    final data = await chatApi.getAllUsers();
    final filtered = _filterOutSelf((data['users'] as List?) ?? []);
    if (!mounted) return;
    setState(() {
      _result = {'count': filtered.length, 'users': filtered};
    });
  }

  void _onSearchChanged(String query) {
    setState(() {});
    _searchDebounce?.cancel();
    _searchDebounce = Timer(const Duration(milliseconds: 250), () {
      if (!mounted) return;
      if (query.trim().isEmpty) {
        _fetchAllUsers();
      } else {
        _filterList(query);
      }
    });
  }

  Future<void> _filterList(String query) async {
    final users = await chatApi.searchUsers(query.toLowerCase().trim());
    final filtered = _filterOutSelf(users);
    if (!mounted) return;
    setState(() {
      _result = {'count': filtered.length, 'users': filtered};
    });
  }

  Future<void> _refreshContacts() async {
    final email = AuthService.instance.currentEmail;
    if (email == null) return;
    final data = await chatApi.getUserContacts(email);
    AppState.instance.updateContacts(data);
  }

  Future<void> _addUserContact(Map<String, dynamic> user) async {
    final email = AuthService.instance.currentEmail;
    final targetId = user['user_id']?.toString();
    if (email == null || targetId == null) return;

    if (AppState.instance.findContactById(targetId) != null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Contact already in your list'),
          duration: Duration(seconds: 1),
        ),
      );
      return;
    }

    HapticFeedback.selectionClick();
    showLoadingDialog(context, 'Adding contact…');
    String status = 'contact_added';
    try {
      final res = await chatApi.addContact(email, targetId);
      status = res['status']?.toString() ?? 'contact_added';
      await _refreshContacts();
    } finally {
      if (mounted) {
        Navigator.pop(context); // close loading dialog
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text(
              status == 'already_exists'
                  ? 'Contact already in your list'
                  : 'Contact added',
            ),
            duration: const Duration(seconds: 1),
          ),
        );
        if (status != 'already_exists') {
          Navigator.pop(context); // return to home
        } else {
          setState(() {});
        }
      }
    }
  }

  void _showJoinGroupDialog() {
    showDialog<void>(
      context: context,
      builder: (_) => _JoinGroupDialog(
        onJoin: (code, dialogContext) async {
          final userId = AuthService.instance.currentEmail;
          if (userId == null) return;

          showLoadingDialog(dialogContext, 'Joining group…');
          try {
            await chatApi.addMemberToGroup(userId, code);
            await _refreshContacts();
          } finally {
            if (dialogContext.mounted) {
              Navigator.pop(dialogContext); // close loading
              Navigator.pop(dialogContext); // close join dialog
            }
            if (mounted) {
              ScaffoldMessenger.of(context).showSnackBar(
                const SnackBar(
                  content: Text('Joined group'),
                  duration: Duration(seconds: 1),
                ),
              );
              Navigator.pop(context); // return to home
            }
          }
        },
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final count = _result['count'] as int?;
    final users = (_result['users'] as List?) ?? [];

    return GestureDetector(
      onTap: () => FocusScope.of(context).unfocus(),
      child: Scaffold(
        backgroundColor: c.isDark ? kBackground : const Color(0xFFEEF3FA),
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
          centerTitle: true,
          title: Text(
            'Add Contacts',
            style: GoogleFonts.josefinSans(
              fontSize: 18,
              fontWeight: FontWeight.w500,
            ),
          ),
        ),
        body: RefreshIndicator(
          color: kPrimaryVariant,
          onRefresh: () async {
            final q = _searchController.text.trim();
            if (q.isEmpty) {
              await _fetchAllUsers();
            } else {
              await _filterList(q);
            }
          },
          child: ListView(
            physics: const BouncingScrollPhysics(
              parent: AlwaysScrollableScrollPhysics(),
            ),
            padding: const EdgeInsets.fromLTRB(14, 14, 14, 28),
            children: [
              TextField(
                controller: _searchController,
                onChanged: _onSearchChanged,
                cursorColor: c.textPrimary,
                style: GoogleFonts.josefinSans(
                  color: c.textPrimary,
                  fontSize: 15,
                ),
                decoration: InputDecoration(
                  prefixIcon: Icon(
                    Icons.search_rounded,
                    size: 21,
                    color: c.textSecondary,
                  ),
                  suffixIcon: _searchController.text.isNotEmpty
                      ? IconButton(
                          icon: Icon(
                            Icons.close_rounded,
                            size: 18,
                            color: c.textSecondary,
                          ),
                          onPressed: () {
                            _searchController.clear();
                            setState(() {});
                            _fetchAllUsers();
                          },
                        )
                      : null,
                  hintText: 'Search by name or email',
                  hintStyle: GoogleFonts.josefinSans(
                    color: c.textSecondary,
                    fontSize: 14,
                  ),
                  contentPadding: const EdgeInsets.symmetric(vertical: 14),
                  fillColor: c.surface,
                  filled: true,
                  enabledBorder: OutlineInputBorder(
                    borderSide: BorderSide(color: c.border),
                    borderRadius: BorderRadius.circular(16),
                  ),
                  focusedBorder: OutlineInputBorder(
                    borderSide: const BorderSide(
                      color: kPrimaryVariant,
                      width: 1.4,
                    ),
                    borderRadius: BorderRadius.circular(16),
                  ),
                ),
              ),
              const SizedBox(height: 12),
              Row(
                children: [
                  Expanded(
                    child: _QuickGroupButton(
                      icon: Icons.group_add_outlined,
                      label: 'Create Group',
                      onTap: () {
                        HapticFeedback.selectionClick();
                        Navigator.push(
                          context,
                          MaterialPageRoute(
                            builder: (_) => const CreateGroupPage(),
                          ),
                        );
                      },
                    ),
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    child: _QuickGroupButton(
                      icon: Icons.vpn_key_outlined,
                      label: 'Join via Code',
                      onTap: () {
                        HapticFeedback.selectionClick();
                        _showJoinGroupDialog();
                      },
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 20),
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 4),
                child: Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Text(
                      'People on Aera',
                      style: GoogleFonts.josefinSans(
                        fontSize: 13.5,
                        fontWeight: FontWeight.w600,
                        color: c.isDark ? c.textSecondary : kPrimaryVariant,
                      ),
                    ),
                    if (count != null && count > 0)
                      Text(
                        '$count',
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 12,
                          color: c.textSecondary,
                        ),
                      ),
                  ],
                ),
              ),
              const SizedBox(height: 8),
              AnimatedSwitcher(
                duration: const Duration(milliseconds: 220),
                switchInCurve: Curves.easeOutCubic,
                child: count == null
                    ? const PeopleSkeletonList(key: ValueKey('add_loading'))
                    : count == 0
                        ? Column(
                            key: const ValueKey('add_empty'),
                            children: [
                              const SizedBox(height: 80),
                              Center(
                                child: Icon(
                                  Icons.person_search_outlined,
                                  size: 46,
                                  color: c.textSecondary.withValues(alpha: 0.75),
                                ),
                              ),
                              const SizedBox(height: 12),
                              Text(
                                'No users found',
                                textAlign: TextAlign.center,
                                style: GoogleFonts.josefinSans(
                                  fontSize: 16,
                                  fontWeight: FontWeight.w500,
                                  color: c.textPrimary,
                                ),
                              ),
                              const SizedBox(height: 4),
                              Text(
                                'Try searching a different name or email',
                                textAlign: TextAlign.center,
                                style: GoogleFonts.josefinSans(
                                  fontSize: 13,
                                  color: c.textSecondary,
                                ),
                              ),
                            ],
                          )
                        : Material(
                            key: const ValueKey('add_list'),
                            color: c.surface,
                            borderRadius: BorderRadius.circular(16),
                            clipBehavior: Clip.antiAlias,
                            child: ListView.separated(
                              shrinkWrap: true,
                              physics: const NeverScrollableScrollPhysics(),
                              itemCount: users.length,
                              separatorBuilder: (_, __) => Divider(
                                height: 1,
                                thickness: 0.7,
                                indent: 72,
                                color: c.divider,
                              ),
                              itemBuilder: (_, index) {
                                final user = Map<String, dynamic>.from(
                                  users[index] as Map,
                                );
                                final pic = user['profile_pic']?.toString() ??
                                    AppConstants.defaultAvatarUrl;
                                final name = user['name']?.toString() ?? 'User';
                                final uid = user['user_id']?.toString() ?? '';
                                final alreadyAdded =
                                    AppState.instance.findContactById(uid) !=
                                        null;

                                return InkWell(
                                  onTap: () => _addUserContact(user),
                                  splashColor:
                                      kPrimaryVariant.withValues(alpha: 0.12),
                                  child: Padding(
                                    padding: const EdgeInsets.symmetric(
                                      horizontal: 14,
                                      vertical: 11,
                                    ),
                                    child: Row(
                                      children: [
                                        UserAvatar(
                                          imageUrl: pic,
                                          size: 46,
                                          borderRadius: 14,
                                        ),
                                        const SizedBox(width: 12),
                                        Expanded(
                                          child: Column(
                                            crossAxisAlignment:
                                                CrossAxisAlignment.start,
                                            children: [
                                              Text(
                                                name,
                                                maxLines: 1,
                                                overflow: TextOverflow.ellipsis,
                                                style: GoogleFonts.josefinSans(
                                                  fontWeight: FontWeight.w500,
                                                  fontSize: 15,
                                                  color: c.textPrimary,
                                                ),
                                              ),
                                              const SizedBox(height: 2),
                                              Text(
                                                uid,
                                                maxLines: 1,
                                                overflow: TextOverflow.ellipsis,
                                                style: GoogleFonts.josefinSans(
                                                  color: c.textSecondary,
                                                  fontSize: 12.5,
                                                ),
                                              ),
                                            ],
                                          ),
                                        ),
                                        const SizedBox(width: 10),
                                        Container(
                                          padding: const EdgeInsets.symmetric(
                                            horizontal: 12,
                                            vertical: 6,
                                          ),
                                          decoration: BoxDecoration(
                                            color: alreadyAdded
                                                ? c.inputBg
                                                : kPrimaryVariant,
                                            borderRadius:
                                                BorderRadius.circular(18),
                                          ),
                                          child: Text(
                                            alreadyAdded ? 'Added' : 'Add',
                                            style: GoogleFonts.josefinSans(
                                              fontSize: 12.5,
                                              fontWeight: FontWeight.w500,
                                              color: alreadyAdded
                                                  ? c.textSecondary
                                                  : Colors.white,
                                            ),
                                          ),
                                        ),
                                      ],
                                    ),
                                  ),
                                );
                              },
                            ),
                          ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _JoinGroupDialog extends StatefulWidget {
  final Future<void> Function(String code, BuildContext dialogContext) onJoin;

  const _JoinGroupDialog({required this.onJoin});

  @override
  State<_JoinGroupDialog> createState() => _JoinGroupDialogState();
}

class _JoinGroupDialogState extends State<_JoinGroupDialog> {
  final TextEditingController _codeController = TextEditingController();

  @override
  void dispose() {
    _codeController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    return AlertDialog(
      backgroundColor: c.surface,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(20),
        side: BorderSide(color: c.border),
      ),
      title: Text(
        'Join a Group',
        style: GoogleFonts.josefinSans(
          fontWeight: FontWeight.w600,
          color: c.textPrimary,
          fontSize: 18,
        ),
      ),
      content: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Text(
            'Enter the invite code shared by a group member.',
            style: GoogleFonts.josefinSans(
              color: c.textSecondary,
              fontSize: 13.5,
            ),
          ),
          const SizedBox(height: 14),
          TextField(
            controller: _codeController,
            autofocus: true,
            cursorColor: c.textPrimary,
            style: GoogleFonts.josefinSans(color: c.textPrimary),
            decoration: InputDecoration(
              prefixIcon: Icon(
                Icons.vpn_key_outlined,
                size: 20,
                color: c.textSecondary,
              ),
              hintText: 'Group code',
              hintStyle: GoogleFonts.josefinSans(color: kTextHint),
              fillColor: c.inputBg,
              filled: true,
              enabledBorder: OutlineInputBorder(
                borderSide: BorderSide(color: c.border),
                borderRadius: BorderRadius.circular(14),
              ),
              focusedBorder: OutlineInputBorder(
                borderSide: const BorderSide(
                  color: kPrimaryVariant,
                  width: 1.4,
                ),
                borderRadius: BorderRadius.circular(14),
              ),
            ),
          ),
        ],
      ),
      actions: [
        TextButton(
          onPressed: () => Navigator.pop(context),
          child: Text(
            'Cancel',
            style: GoogleFonts.josefinSans(color: c.textSecondary),
          ),
        ),
        ElevatedButton(
          style: ElevatedButton.styleFrom(
            backgroundColor: kPrimaryVariant,
            foregroundColor: Colors.white,
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(12),
            ),
          ),
          onPressed: () {
            HapticFeedback.mediumImpact();
            final code = _codeController.text.trim();
            if (code.isEmpty) return;
            widget.onJoin(code, context);
          },
          child: Text(
            'Join',
            style: GoogleFonts.josefinSans(
              color: Colors.white,
              fontWeight: FontWeight.w500,
            ),
          ),
        ),
      ],
    );
  }
}

class _QuickGroupButton extends StatelessWidget {
  final IconData icon;
  final String label;
  final VoidCallback onTap;

  const _QuickGroupButton({
    required this.icon,
    required this.label,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    return Material(
      color: c.surface,
      borderRadius: BorderRadius.circular(14),
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: onTap,
        splashColor: kPrimaryVariant.withValues(alpha: 0.12),
        child: Container(
          height: 50,
          padding: const EdgeInsets.symmetric(horizontal: 12),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(14),
            border: Border.all(color: c.border),
          ),
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              Icon(
                icon,
                size: 19,
                color: c.isDark ? c.textPrimary : kPrimaryVariant,
              ),
              const SizedBox(width: 8),
              Flexible(
                child: Text(
                  label,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.josefinSans(
                    fontSize: 13.5,
                    fontWeight: FontWeight.w500,
                    color: c.textPrimary,
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
