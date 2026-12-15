#!/usr/bin/env bash

ALIAS_FILE="$HOME/.bash_aliases"
touch "$ALIAS_FILE"

# Fonction pour ajouter un alias seulement s'il n'existe pas déjà
add_alias() {
  local line="$1"
  grep -qF "$line" "$ALIAS_FILE" || echo "$line" >> "$ALIAS_FILE"
}

# Déduplique ~/.bash_aliases (init.sh du TP duplique alias cm à chaque exécution)
if [ -s "$ALIAS_FILE" ]; then
  awk '!seen[$0]++' "$ALIAS_FILE" > "${ALIAS_FILE}.tmp" && mv "${ALIAS_FILE}.tmp" "$ALIAS_FILE"
fi

# Alias ROS / TP3 (Suiveur de balle)
add_alias 'alias cm="cd ~/catkin_ws && catkin_make && source devel/setup.bash && cd"'
add_alias 'alias cls="clear"'
add_alias 'alias robot_rpi="~/run_robot_rpi.sh 1"'
add_alias 'alias suiveur="roslaunch suiveur_ball run.launch"'
add_alias 'alias chmod_tp3="chmod +x ~/catkin_ws/src/suiveur_ball/src/scripts/*.py"'
add_alias 'alias teleop="roslaunch turtlebot3_teleop turtlebot3_teleop_key.launch"'

# Recharge les alias et l'environnement ROS dans le terminal courant
source "$ALIAS_FILE" 2>/dev/null
source ~/catkin_ws/devel/setup.bash 2>/dev/null

echo "Init aliases TP3 done !"
