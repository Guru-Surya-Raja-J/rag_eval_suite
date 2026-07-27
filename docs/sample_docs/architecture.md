# SecOps Cloud Platform v4.2 - System Architecture

## 1. Authentication & Session Management
The platform utilizes JSON Web Tokens (JWT) for secure authentication. Upon successful authentication at `/api/v1/auth/login`, the client receives:
* An `access_token` (valid for 15 minutes, signed with HMAC-SHA256).
* A `refresh_token` (valid for 7 days, stored in a secure HttpOnly cookie).

To maintain sessions, the client must request a new access token from `/api/v1/auth/refresh` before expiry.

## 2. Database Schema
The primary datastore is PostgreSQL. The database contains three critical tables:
* `users`: Stores user credentials and role-based permissions (`admin`, `operator`, `auditor`).
* `audit_logs`: A write-once table storing all user activities, signed with an integrity hash.
* `policies`: Stores security configuration profiles containing active firewall rules.

## 3. Network Topology & Egress Security
All traffic is routed through a virtual private cloud (VPC). The ingress controller restricts access to port 443 only. All outgoing requests must route through an outbound egress proxy (`egress-proxy.secops.internal`) which blocks unapproved domains and logs outgoing payloads. VPC peering is strictly limited to authorized database subnets.
