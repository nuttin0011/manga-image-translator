import os
import json
import subprocess
import gc
import shutil

from app.core import local_llm


class Pipeline:
    """Handles the execution of the backend translation process."""

    def __init__(self, app, python_executable, temp_dir):
        """Handles the execution of the backend translation process."""
        self.app = app
        self.python_executable = python_executable
        self.temp_dir = temp_dir
        os.makedirs(self.temp_dir, exist_ok=True)
        self.process = None
        self._stopped_by_user = False
        self.llm_servers = local_llm.Servers()

    def _resolve_gpt_config(self, config_dict, log_callback):
        """The prompt file as a full path: the backend opens it from its own working folder."""
        translator = config_dict.get('translator') or {}
        name = translator.get('gpt_config')
        if not name or os.path.isabs(name):
            return
        for folder in (os.path.join(self.app.project_base_dir, "MangaStudio_Data", "gpt_configs"),
                       self.app.project_base_dir):
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                translator['gpt_config'] = path
                return
        log_callback("WARNING", f"Prompt file '{name}' is not in MangaStudio_Data/gpt_configs; "
                                f"the translator's built-in prompt is used.")
        translator.pop('gpt_config')

    def _llm_args(self, settings, command, log_callback):
        """Start the local LLM server a job needs; its settings go to the backend as variables. None: do not run."""
        problem = local_llm.refine_problem(settings)
        if problem:
            log_callback("ERROR", problem)
            return None
        if not self.llm_servers.prepare(settings, log_callback):
            return None
        pages = local_llm.context_pages(settings)
        if pages:
            command.extend(["--context-size", str(pages)])
        return local_llm.backend_env(settings)

    @staticmethod
    def _kernel_size_arg(value, log_callback):
        """The mask kernel size as a --kernel-size value (a positive odd number), or None to keep the default."""
        if value in (None, ""):
            return None
        try:
            size = int(str(value).strip())
        except ValueError:
            size = 0
        if size < 1 or size % 2 == 0:
            log_callback("WARNING", f"Mask Kernel Size must be a positive odd number, not '{value}'; using the default.")
            return None
        return str(size)

    def run(self, job, output_path, config_dict, log_callback, is_verbose=False, output_format='png',
            pages_per_round=None):
        """
        Runs a job using a provided configuration dictionary.
        Now supports passing all command line arguments.
        pages_per_round: run stage by stage, this many pages per round, freeing each stage's models.
        """
        log_callback("PIPELINE", f"Starting job '{os.path.basename(job['source_path'])}'.")
        self._stopped_by_user = False
        config_path = ""

        try:
            # --- Extract all potential CLI arguments from the config dict ---
            font_path = config_dict.pop('font_path', None)
            pre_dict_path = config_dict.pop('pre_dict_path', None)
            post_dict_path = config_dict.pop('post_dict_path', None)
            kernel_size = self._kernel_size_arg(config_dict.pop('kernel_size', None), log_callback)
            self._resolve_gpt_config(config_dict, log_callback)

            config_path = os.path.join(self.temp_dir, f"temp_config_job_{job['id']}.json")
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=4)

            command = [self.python_executable, "-m", "manga_translator", "local", "-i", job['source_path'], "-o", output_path, "--config-file", config_path]
            
            # --- Add all optional arguments if they exist ---
            if is_verbose:
                command.append("-v")
            if output_format:
                command.extend(["--format", output_format])
            if font_path:
                # The path should be absolute for the backend
                command.extend(["--font-path", os.path.join(self.app.project_base_dir, font_path)])
            if pre_dict_path:
                command.extend(["--pre-dict", os.path.join(self.app.project_base_dir, pre_dict_path)])
            if post_dict_path:
                command.extend(["--post-dict", os.path.join(self.app.project_base_dir, post_dict_path)])
            if kernel_size:
                command.extend(["--kernel-size", kernel_size])

            if job['settings'].get('processing_device') == 'NVIDIA GPU':
                command.append("--use-gpu")
            if pages_per_round:
                command.extend(["--batch-size", str(pages_per_round), "--unload-between-stages"])
            llm_env = self._llm_args(job['settings'], command, log_callback)
            if llm_env is None:
                return False

            return self._execute_subprocess(log_callback, command, env=llm_env)
        except Exception as e:
            log_callback("ERROR", f"Critical error preparing job: {e}")
            return False
        finally:
            if config_path and os.path.exists(config_path):
                try: os.remove(config_path)
                except: pass
            self._cleanup_memory(log_callback)

    def run_single_image_test(self, test_image_path, output_path, config_dict, log_callback, is_verbose=False,
                              settings=None):
        """Runs the pipeline for a single test image using a provided config (settings: for the local LLM)."""
        log_callback("PIPELINE", f"Starting visual test for: {os.path.basename(test_image_path)}")
        self._stopped_by_user = False

        temp_input_dir = os.path.join(self.temp_dir, "visual_test_input")
        if os.path.exists(temp_input_dir):
            shutil.rmtree(temp_input_dir)
        os.makedirs(temp_input_dir)

        config_path = ""

        try:
            shutil.copy(test_image_path, temp_input_dir)

            output_format = config_dict.pop('output_format_cli', None)
            self._resolve_gpt_config(config_dict, log_callback)

            config_path = os.path.join(self.temp_dir, "temp_config_visual_test.json")
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=4)

            command = [self.python_executable, "-m", "manga_translator", "local", "-i", temp_input_dir, "-o", output_path, "--config-file", config_path]

            if is_verbose:
                command.append("-v")

            if output_format:
                command.extend(["-f", output_format])

            if config_dict.get('processing_device') == 'NVIDIA GPU':
                command.append("--use-gpu")
            llm_env = self._llm_args(settings or {}, command, log_callback)
            if llm_env is None:
                return False

            return self._execute_subprocess(log_callback, command, env=llm_env)
        except Exception as e:
            log_callback("ERROR", f"Visual test preparation failed: {e}")
            return False
        finally:
            if os.path.exists(temp_input_dir):
                shutil.rmtree(temp_input_dir)
            if config_path and os.path.exists(config_path):
                try:
                    os.remove(config_path)
                except:
                    pass
            self._cleanup_memory(log_callback)

    def _execute_subprocess(self, log_callback, command, env=None):
        """
        Executes the given command, now also checks the output stream for error keywords
        to determine the true success of the operation. env: extra variables for the backend.
        """
        log_callback("DEBUG", f"Executing: {' '.join(command)}")
        my_env = os.environ.copy()
        my_env.update(env or {})
        my_env["PYTHONUTF8"] = "1"

        has_failed = False  # Flag to track if we've seen an error message

        process = None  # this run's own; self.process is only what Stop kills
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding='utf-8',
                errors='replace',
                env=my_env,
                creationflags=local_llm.NO_WINDOW
            )
            self.process = process
            for line in iter(process.stdout.readline, ''):
                if self._stopped_by_user:
                    log_callback("WARNING", "User interrupt received, stopping process.")
                    break

                stripped_line = line.strip()
                if stripped_line:
                    log_callback("RAW", stripped_line)
                    # --- NEW ERROR CHECKING ---
                    # Check for keywords that indicate a failure, even if the process exits cleanly.
                    if stripped_line.startswith("ERROR:") or "Traceback (most recent call last)" in stripped_line:
                        has_failed = True

            return_code = process.wait()

            if self._stopped_by_user:
                return False

            # The job is only successful if the return code is 0 AND we haven't seen any error flags.
            return return_code == 0 and not has_failed

        except Exception as e:
            if not self._stopped_by_user:
                log_callback("ERROR", f"Subprocess execution failed: {e}")
            return False
        finally:
            if self.process is process:
                self.process = None

    def stop(self, log_callback):
        """Stops the currently running subprocess."""
        if self.process and self.process.poll() is None:
            log_callback("PIPELINE", "Attempting to terminate running process...")
            self._stopped_by_user = True
            try:
                self.process.kill()
                log_callback("SUCCESS", "Process terminated by user.")
                return True
            except Exception as e:
                log_callback("ERROR", f"Failed to kill process: {e}")
                return False
        return False

    def _cleanup_memory(self, log_callback):
        log_callback("DEBUG", "Performing memory cleanup...")
        gc.collect()  # the models live in the backend process, which hands its GPU memory back when it exits
