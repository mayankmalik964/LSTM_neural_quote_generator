import subprocess
import sys
import os
import tkinter as tk
from tkinter import messagebox
import threading

class StreamlitLauncherApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Neural Quote Generator Launcher")
        self.root.geometry("450x250")
        self.root.resizable(False, False)
        
        # Modern Dark/Cyberpunk-ish Tkinter Theme
        self.root.configure(bg="#0a0a12")
        
        # Title Label
        title_lbl = tk.Label(
            root, 
            text="⚡ NEURAL QUOTE GENERATOR", 
            font=("Courier New", 16, "bold"), 
            fg="#00f0ff", 
            bg="#0a0a12"
        )
        title_lbl.pack(pady=20)
        
        # Status Label
        self.status_lbl = tk.Label(
            root, 
            text="Status: Offline", 
            font=("Courier New", 12), 
            fg="#8892b0", 
            bg="#0a0a12"
        )
        self.status_lbl.pack(pady=10)
        
        # Control Button
        self.btn_control = tk.Button(
            root, 
            text="START SERVER", 
            font=("Courier New", 11, "bold"),
            bg="#112240", 
            fg="#00f0ff", 
            activebackground="#00f0ff",
            activeforeground="#0a0a12",
            bd=1, 
            relief="flat",
            width=20,
            height=2,
            command=self.toggle_server
        )
        self.btn_control.pack(pady=20)
        
        # Info Label
        info_lbl = tk.Label(
            root, 
            text="Closing this window will automatically stop the server.", 
            font=("Courier New", 8), 
            fg="#8892b0", 
            bg="#0a0a12"
        )
        info_lbl.pack(side="bottom", pady=10)
        
        self.process = None
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def toggle_server(self):
        if self.process is None:
            self.start_server()
        else:
            self.stop_server()

    def start_server(self):
        self.status_lbl.config(text="Status: Starting...", fg="#f0ff00")
        self.root.update()
        
        # Determine project directory (supports PyInstaller bundle paths)
        if getattr(sys, 'frozen', False):
            script_dir = os.path.dirname(sys.executable)
        else:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            
        os.chdir(script_dir)
        
        # Command to run Streamlit
        # Using streamlit run app.py with specific options
        cmd = ["streamlit", "run", "app.py", "--server.headless", "false", "--browser.gatherUsageStats", "false"]
        
        try:
            # CREATE_NO_WINDOW creation flag prevents a blank command prompt window from popping up
            # only on Windows.
            creationflags = 0
            if sys.platform == "win32":
                creationflags = subprocess.CREATE_NO_WINDOW
                
            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=creationflags,
                text=True
            )
            
            # Start a thread to monitor if the process dies unexpectedly
            threading.Thread(target=self.monitor_process, daemon=True).start()
            
            self.status_lbl.config(text="Status: Running (Web UI Opening)", fg="#00ff88")
            self.btn_control.config(text="STOP SERVER", fg="#ff00e5", bg="#112240")
        except Exception as e:
            self.status_lbl.config(text="Status: Failed to Start", fg="#ff00e5")
            messagebox.showerror("Error", f"Could not start Streamlit server:\n{str(e)}")
            self.process = None

    def monitor_process(self):
        if self.process:
            self.process.wait()
            # If we didn't stop it intentionally, update UI
            if self.process is not None:
                self.root.after(0, self.on_process_ended)

    def on_process_ended(self):
        self.process = None
        self.status_lbl.config(text="Status: Offline", fg="#8892b0")
        self.btn_control.config(text="START SERVER", fg="#00f0ff", bg="#112240")

    def stop_server(self):
        if self.process:
            self.status_lbl.config(text="Status: Stopping...", fg="#f0ff00")
            self.root.update()
            
            p = self.process
            self.process = None # Prevents monitor thread from triggering on_process_ended
            
            # Terminate the process tree
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                p.terminate()
                
            self.status_lbl.config(text="Status: Offline", fg="#8892b0")
            self.btn_control.config(text="START SERVER", fg="#00f0ff", bg="#112240")

    def on_closing(self):
        if self.process:
            if messagebox.askokcancel("Quit", "Stop the server and close the launcher?"):
                self.stop_server()
                self.root.destroy()
        else:
            self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = StreamlitLauncherApp(root)
    root.mainloop()
