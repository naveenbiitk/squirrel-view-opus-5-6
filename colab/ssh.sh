# Sourced by push.sh and pull.sh: ssh and rsync to a Colab session made with the colab CLI (`colab new -s NAME --gpu L4`).
# A runtime takes only one SSH connection at a time, so everything shares one through a control socket.
export PYTHON_KEYRING_BACKEND=${PYTHON_KEYRING_BACKEND:-keyring.backends.fail.Keyring}      # do not wait for a locked desktop keyring; "fail" also leaves the CLI's saved login alone ("null" makes it delete it)
mkdir -p ~/.cache/catview; chmod 700 ~/.cache/catview
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=20 -o ConnectTimeout=60 -o ControlMaster=auto -o ControlPersist=600 -o ControlPath=$HOME/.cache/catview/%n -o ProxyCommand='colab ssh --proxy-mode -s $S'"
remote() { eval "$SSH" 'root@$S' '"$@"'; }
