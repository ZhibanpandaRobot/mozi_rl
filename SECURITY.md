# Security policy / 安全政策

## Reporting a vulnerability

Please do not disclose exploitable vulnerabilities, credentials, device addresses, personal data, or unsafe robot-control details in a public issue. If GitHub private vulnerability reporting is enabled for this repository, use **Security → Advisories → Report a vulnerability**. If it is not available, contact a maintainer through an independently verified private channel and ask for a secure way to share details. Do not post sensitive details publicly while awaiting a channel. Maintainers must enable private reporting or publish a verified private contact before announcing this policy as operational; response times and supported versions have not yet been established.

Include the affected revision, environment, impact and minimal reproduction without real credentials or third-party restricted files. Maintainers should coordinate a fix and disclosure with the reporter. Acknowledgement and remediation timelines are not guaranteed.

Robot policies, imported motion files and model weights require particular care. Run hardware tests only with appropriate safeguards and verified limits; simulation success is not a safety guarantee. Only load pickle files and model weights from trusted sources.

## 报告安全问题

请勿在公开 Issue 中披露可利用漏洞、凭据、设备地址、个人信息或可能导致机器人受损的控制细节。如果本仓库已启用 GitHub 私密漏洞报告，请通过 **Security → Advisories → Report a vulnerability** 报告；如果不可用，请通过独立核实的私密渠道联系维护者，先确认安全的材料传递方式。在获得渠道前不要公开敏感细节。维护者在宣布本政策可用前，应启用私密报告或公布经验证的私密联系方式；响应时间和受支持版本目前尚未确定。

请提供受影响版本、环境、影响及最小复现，不要附带真实凭据或受限的第三方文件。维护者应与报告者协商修复和披露；目前不承诺固定响应或修复时间。

机器人策略、外部动作文件和模型权重需要特别注意。实机测试应配备安全防护并使用经过验证的限位，仿真成功不代表实机安全；只加载可信来源的 pickle 文件和模型权重。
